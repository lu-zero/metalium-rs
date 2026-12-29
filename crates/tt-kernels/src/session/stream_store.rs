//! Writing a trace's command streams to GDDR, in one region or in pieces.

use tt_device::Transport;

use super::barrier_wait::barrier_entries;
use super::host_dma::HOST_DMA_STAGING;
use super::probes::PROBE_FLIP_STAGED;
use super::{Session, RESET_BUDGET, TRACE_PIECE_BYTES};
use crate::tensor::{self, TensorError};
use crate::trace;

/// One unit's trace stream carved into the staging ring and waiting to be
/// encoded in parallel before [`Session::flush_trace_writes`] queues the DMA.
enum StagedEncode {
    /// One contiguous region on a single channel, encoded straight into `buf[at..at + len]`.
    Single {
        uc: trace::UnitCapture,
        channel: u32,
        base: u64,
        sections: Vec<trace::SectionAt>,
        at: usize,
        len: usize,
    },
    /// A multi-piece region (`Session::place_pieces`), encoded once into a scratch buffer on the
    /// worker thread and copied piece by piece into pre-carved staging slices.
    Pieces {
        uc: trace::UnitCapture,
        /// `(channel, base, start, end)` for each piece, in region-offset order.
        at_map: Vec<(u32, u64, u64, u64)>,
        sections: Vec<trace::SectionAt>,
        end: usize,
        /// `(start, end, staging_at, piece_len)` for each piece, in strictly increasing
        /// `staging_at` order.
        dests: Vec<(usize, usize, usize, usize)>,
    },
}

/// Trace regions encoded into the staging ring and not yet queued
/// ([`Session::flush_trace_writes`]): each run of bytes and the placement it fills, plus any
/// stream encodings deferred to run in parallel before the ring is flushed.
#[derive(Default)]
pub(super) struct PendingStore {
    pub(super) runs: Vec<tensor::HostBytes>,
    pub(super) placements: Vec<tensor::Slots>,
    encodes: Vec<StagedEncode>,
}

impl<T: Transport> Session<T> {
    /// Room for `end` bytes of unit `u`'s stored trace (its stream and sections, or its program
    /// store): one region on the unit's own channel where one fits (as before), else pieces, each
    /// ending at one of `cuts` (ascending; `end` among them) and at most [`TRACE_PIECE_BYTES`] long
    /// where a cut allows, on the channels in turn from the unit's own, so that no one channel's
    /// largest free run bounds a trace (a stream is one contiguous region on channel `u % 8`
    /// otherwise: Qwen4's 1,024-row chunk was refused with 2.8x its size free there). Each piece:
    /// its placement and the region offsets `[start, end)` it holds. A refusal frees what it took
    /// and is the unit's own channel's refusal, which names its free map.
    pub(super) fn place_pieces(
        &mut self,
        u: usize,
        end: u64,
        cuts: &[u64],
    ) -> Result<Vec<(tensor::Slots, u64, u64)>, TensorError> {
        let most = self.trace_piece_bytes;
        let d = self.dram_state()?;
        let n = d.alloc.channel_count();
        let home = u % n;
        let refused = match most {
            Some(_) => None,
            None => match d.alloc.alloc_on(home, end) {
                Ok(p) => return Ok(vec![(p, 0, end)]),
                Err(e) => Some(e),
            },
        };
        let most = most.unwrap_or(TRACE_PIECE_BYTES).max(1);
        let mut pieces: Vec<(tensor::Slots, u64, u64)> = Vec::new();
        let (mut start, mut next) = (0u64, 0usize);
        while start < end {
            // The longest piece a cut allows within `most`, then shorter ones by halves, down to
            // the next cut whatever its length.
            let first = cuts.partition_point(|&c| c <= start);
            let mut tries = Vec::new();
            let mut room = most;
            loop {
                let last = cuts.partition_point(|&c| c <= start + room);
                let e = cuts[last.max(first + 1) - 1];
                if tries.last() != Some(&e) {
                    tries.push(e);
                }
                if last <= first + 1 {
                    break;
                }
                room /= 2;
            }
            let placed = tries.iter().find_map(|&e| {
                (0..n).find_map(|i| {
                    let c = (home + next + i) % n;
                    d.alloc.alloc_on(c, e - start).ok().map(|p| (p, e, i))
                })
            });
            match placed {
                Some((p, e, i)) => {
                    pieces.push((p, start, e));
                    next += i + 1;
                    start = e;
                }
                None => {
                    for (p, ..) in &pieces {
                        d.alloc.free(p);
                    }
                    return Err(refused.unwrap_or_else(|| {
                        TensorError::Shape(format!(
                            "no channel has room for a {}-byte piece of a stored trace",
                            tries.last().copied().unwrap_or(end) - start
                        ))
                    }));
                }
            }
        }
        Ok(pieces)
    }

    /// The live traces' regions on unit `u` that the held sections of `at` lie in, each once. A trace gone
    /// stale keeps its regions until it is released, so no two of these overlap.
    fn regions_of(&self, u: usize, at: &[trace::SectionAt]) -> Vec<tensor::Slots> {
        let mut regions = std::collections::BTreeMap::new();
        for t in self.traces.values().filter_map(|t| t.units[u].as_ref()) {
            for p in t.stream.iter().chain(&t.borrowed) {
                let r = p.region().expect("a one-channel placement");
                regions.insert((r.channel().index() as u32, r.offset()), p);
            }
        }
        let mut found = std::collections::BTreeMap::new();
        for at in at {
            if let &trace::SectionAt::Held { channel, at } = at {
                let (&key, &p) = regions
                    .range(..=(channel, at))
                    .next_back()
                    .expect("a held section lies in a live trace's region");
                found.insert(key, p.clone());
            }
        }
        found.into_values().collect()
    }

    /// Unit `u`'s captured stream and its packets' sections, laid out for
    /// streaming and written to GDDR in one region: the stream first, then each
    /// section no live trace of the unit has stored, once
    /// ([`trace::lay_sections`]), each `PAIR_CALL` given where its sections lie.
    /// The traces of one step at several lengths have most of theirs in common. One
    /// allocation and one write a unit, rather than a whole slot and a write for
    /// each section.
    ///
    /// **Written by the card's DMA where there is a staging ring**: the
    /// region is encoded straight into the ring ([`trace::encode_region`]) and left in `pending`, which
    /// [`Session::flush_trace_writes`] queues as one upload; a replay's `CALL`s come after its
    /// barrier. Through the BAR (0.14 GB/s on this host, run `1796678205`) only without one.
    /// `generations` is the unit's kernel generations in the capture, taken before any of it
    /// was queued.
    pub(super) fn store_stream(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        use tt_isa::dm::ENTRY_BYTES;
        debug_assert_eq!(uc.pending_sections.len(), 2 * uc.pair_calls.len());
        trace::compress_unit_capture(&mut uc);
        let top = trace::chunked_len(&uc.stream);
        // A section some live trace has stored on the unit already is read from there.
        let live = self.traces.values().filter(|t| t.epoch == self.epoch);
        let held = live.filter_map(|t| t.units[u].as_ref());
        let held = held.flat_map(|t| &t.kept_sections);
        let laid = trace::lay_sections(top, &uc.pending_sections, held);
        let (end, borrowed) = (laid.end, self.regions_of(u, &laid.at));
        // Each unit's on its own channel where it fits, so the movers' reads of their streams
        // spread out; else in pieces (`place_pieces`): the stream cut between chunks, a section
        // never cut.
        let chunk_bytes = tt_isa::dm::TRACE_CHUNK_ENTRIES as u64 * ENTRY_BYTES;
        let stream_bytes = top as u64 * ENTRY_BYTES;
        let mut cuts: Vec<u64> = (1..)
            .map(|k| k * chunk_bytes)
            .take_while(|&c| c < stream_bytes)
            .chain(laid.new_at())
            .chain([end])
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let pieces = self.place_pieces(u, end, &cuts)?;
        if pieces.len() > 1 {
            return self.store_stream_pieces(u, uc, generations, pending, pieces, laid, top);
        }
        let region = pieces.into_iter().next().expect("one piece").0;
        let range = region.region().expect("a one-channel placement");
        let (channel, base) = (range.channel().index() as u32, range.offset());
        let len = range.len() as usize;
        let kept_sections = laid.kept(|at| (channel, base + at));
        let mut composition = trace::Composition::of(&uc.stream, top);
        composition.add(&uc.sections_composition);
        let top_level_padding = (top - uc.stream.len()) as u32;
        let closing_entries = uc.closing;
        let program_segments = uc.program_segments;
        let barriers = barrier_entries(&uc.stream);
        let held_programs = std::mem::take(&mut uc.held_programs);
        let sections = std::mem::take(&mut uc.sections);
        let dma = len <= HOST_DMA_STAGING && self.staging().is_some();
        let wrote: Result<(), TensorError> = if dma {
            (|| {
                if self.staging_at.next_multiple_of(64) + len > HOST_DMA_STAGING {
                    // The ring wraps: what is encoded in it goes first.
                    self.flush_trace_writes(pending)?;
                }
                let at = self.staging_region_aligned(len)?;
                let host_noc = self.staging().expect("checked above").noc_address();
                pending.encodes.push(StagedEncode::Single {
                    uc,
                    channel,
                    base,
                    sections: laid.at,
                    at,
                    len,
                });
                pending.runs.push(tensor::HostBytes {
                    channel,
                    offset: base,
                    len: len as u64,
                    host: host_noc + at as u64,
                });
                pending.placements.push(region.clone());
                Ok(())
            })()
        } else {
            let written = crate::startup::span(crate::startup::Stage::StreamWrite);
            written.bytes(len as u64);
            let mut bytes = vec![0u8; len];
            trace::encode_region(&uc, &|at| (channel, base + at), &laid.at, &mut bytes);
            let Session { dev, dram, .. } = self;
            let d = dram.as_mut().expect("checked at the capture's start");
            dev.dram_write(&d.w4, range, &bytes).map_err(Into::into)
        };
        if let Err(e) = wrote {
            if self.staging_busy {
                let _ = self.sync();
            }
            if let Ok(d) = self.dram_state() {
                d.alloc.free(&region);
            }
            return Err(e);
        }
        Ok(trace::UnitTrace {
            calls: vec![[channel, base as u32, top as u32]],
            kept_sections,
            borrowed,
            generations,
            held_programs,
            programs: Vec::new(),
            program_store: Vec::new(),
            restore_reads: Vec::new(),
            restore_calls: Vec::new(),
            restored: None,
            stream_programs: Vec::new(),
            stream_copies: Vec::new(),
            program_segments,
            walked: None,
            settled: None,
            transitions: Vec::new(),
            sections,
            composition,
            top_level_entries: top as u32,
            top_level_padding,
            closing_entries,
            gddr_bytes: range.len(),
            barriers,
            stream: vec![region],
        })
    }

    /// [`Session::store_stream`]'s region in `pieces` (`Session::place_pieces`): encoded once on
    /// the host, each `PAIR_CALL` naming its sections' pieces, and each piece written where it
    /// lies (through the staging ring where the whole fits it); a `CALL` for each piece that
    /// holds stream entries.
    #[allow(clippy::too_many_arguments)]
    fn store_stream_pieces(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
        pieces: Vec<(tensor::Slots, u64, u64)>,
        laid: trace::LaidSections,
        top: usize,
    ) -> Result<trace::UnitTrace, TensorError> {
        use tt_isa::dm::ENTRY_BYTES;
        let at: Vec<(u32, u64, u64, u64)> = pieces
            .iter()
            .map(|(p, start, end)| {
                let r = p.region().expect("a one-channel placement");
                (r.channel().index() as u32, r.offset(), *start, *end)
            })
            .collect();
        let end = at.last().map_or(0, |&(.., e)| e);
        let place = |at: &[(u32, u64, u64, u64)], off: u64| {
            let &(channel, base, start, _) = at
                .iter()
                .find(|&&(_, _, s, e)| s <= off && off < e)
                .expect("every offset in a piece");
            (channel, base + off - start)
        };
        let kept_sections = laid.kept(|off| place(&at, off));
        let borrowed = self.regions_of(u, &laid.at);
        let stream_bytes = top as u64 * ENTRY_BYTES;
        let calls = at
            .iter()
            .filter(|&&(_, _, start, _)| start < stream_bytes)
            .map(|&(channel, base, start, e)| {
                let entries = (e.min(stream_bytes) - start) / ENTRY_BYTES;
                [channel, base as u32, entries as u32]
            })
            .collect();
        let mut composition = trace::Composition::of(&uc.stream, top);
        composition.add(&uc.sections_composition);
        let top_level_padding = (top - uc.stream.len()) as u32;
        let closing_entries = uc.closing;
        let program_segments = uc.program_segments;
        let barriers = barrier_entries(&uc.stream);
        let held_programs = std::mem::take(&mut uc.held_programs);
        let sections = std::mem::take(&mut uc.sections);
        let gddr_bytes = pieces
            .iter()
            .map(|(p, ..)| p.region().map_or(0, |r| r.len()))
            .sum();
        let align = tt_isa::dram::ALIGN as usize;
        let from_zero = pieces.iter().fold(0usize, |acc, (p, ..)| {
            acc.next_multiple_of(align)
                + p.region().expect("a one-channel placement").len() as usize
        });
        let all_staged = from_zero <= HOST_DMA_STAGING && self.staging().is_some();
        let wrote: Result<(), TensorError> = if all_staged {
            (|| {
                let sim = pieces.iter().fold(self.staging_at, |acc, (p, ..)| {
                    acc.next_multiple_of(align)
                        + p.region().expect("a one-channel placement").len() as usize
                });
                if sim > HOST_DMA_STAGING {
                    // Wrap cleanly to 0 before carving so every piece in this unit lies in
                    // strictly increasing staging order within one window.
                    self.flush_trace_writes(pending)?;
                    if self.staging_busy {
                        self.sync()?;
                    }
                    self.staging_at = 0;
                }
                let host_noc = self.staging().expect("checked above").noc_address();
                let mut dests = Vec::with_capacity(pieces.len());
                for ((p, start, e), &(channel, base, ..)) in pieces.iter().zip(&at) {
                    let piece_len = p.region().expect("a one-channel placement").len() as usize;
                    let staging_at = self.staging_region_aligned(piece_len)?;
                    dests.push((*start as usize, *e as usize, staging_at, piece_len));
                    pending.runs.push(tensor::HostBytes {
                        channel,
                        offset: base,
                        len: piece_len as u64,
                        host: host_noc + staging_at as u64,
                    });
                    pending.placements.push(p.clone());
                }
                pending.encodes.push(StagedEncode::Pieces {
                    uc,
                    at_map: at,
                    sections: laid.at,
                    end: end as usize,
                    dests,
                });
                Ok(())
            })()
        } else {
            let mut bytes = vec![0u8; end as usize];
            trace::encode_region(&uc, &|off| place(&at, off), &laid.at, &mut bytes);
            let written = crate::startup::span(crate::startup::Stage::StreamWrite);
            written.bytes(end);
            let mut result: Result<(), TensorError> = Ok(());
            for ((p, start, e), &(channel, base, ..)) in pieces.iter().zip(&at) {
                let range = p.region().expect("a one-channel placement");
                let piece_len = range.len() as usize;
                let src = &bytes[*start as usize..*e as usize];
                let dma = piece_len <= HOST_DMA_STAGING && self.staging().is_some();
                result = if dma {
                    (|| {
                        if self.staging_at.next_multiple_of(64) + piece_len > HOST_DMA_STAGING {
                            self.flush_trace_writes(pending)?;
                        }
                        let staging_at = self.staging_region_aligned(piece_len)?;
                        let host = self.staging().expect("checked above");
                        host.with_bytes(&mut |buf| {
                            buf[staging_at..staging_at + src.len()].copy_from_slice(src);
                            buf[staging_at + src.len()..staging_at + piece_len].fill(0);
                        });
                        pending.runs.push(tensor::HostBytes {
                            channel,
                            offset: base,
                            len: piece_len as u64,
                            host: host.noc_address() + staging_at as u64,
                        });
                        pending.placements.push(p.clone());
                        Ok(())
                    })()
                } else {
                    let Session { dev, dram, .. } = self;
                    let d = dram.as_mut().expect("checked at the capture's start");
                    if src.len() == piece_len {
                        dev.dram_write(&d.w4, range, src).map_err(Into::into)
                    } else {
                        let mut piece = vec![0u8; piece_len];
                        piece[..src.len()].copy_from_slice(src);
                        dev.dram_write(&d.w4, range, &piece).map_err(Into::into)
                    }
                };
                if result.is_err() {
                    break;
                }
            }
            result
        };
        if let Err(e) = wrote {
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
        let _ = u;
        Ok(trace::UnitTrace {
            calls,
            kept_sections,
            borrowed,
            generations,
            held_programs,
            programs: Vec::new(),
            program_store: Vec::new(),
            restore_reads: Vec::new(),
            restore_calls: Vec::new(),
            restored: None,
            stream_programs: Vec::new(),
            stream_copies: Vec::new(),
            program_segments,
            walked: None,
            settled: None,
            transitions: Vec::new(),
            sections,
            composition,
            top_level_entries: top as u32,
            top_level_padding,
            closing_entries,
            gddr_bytes,
            barriers,
            stream: pieces.into_iter().map(|(p, ..)| p).collect(),
        })
    }

    /// Encode every deferred unit stream in `encodes` into its pre-carved disjoint slice(s) of
    /// the staging ring, in parallel across CPU cores when substantial.
    fn encode_pending(&mut self, encodes: &mut Vec<StagedEncode>) {
        if encodes.is_empty() {
            return;
        }
        let tasks = std::mem::take(encodes);
        let total_bytes: u64 = tasks
            .iter()
            .map(|t| match t {
                StagedEncode::Single { len, .. } => *len as u64,
                StagedEncode::Pieces { end, .. } => *end as u64,
            })
            .sum();
        let written = crate::startup::span(crate::startup::Stage::StreamWrite);
        written.bytes(total_bytes);
        let flip = PROBE_FLIP_STAGED.load(std::sync::atomic::Ordering::Relaxed);
        let host = self
            .staging()
            .expect("staged encodes are only queued with DMA staging");
        host.with_bytes(&mut |buf| {
            enum Work<'a> {
                Single {
                    uc: &'a trace::UnitCapture,
                    channel: u32,
                    base: u64,
                    sections: &'a [trace::SectionAt],
                    dst: &'a mut [u8],
                },
                Pieces {
                    uc: &'a trace::UnitCapture,
                    at_map: &'a [(u32, u64, u64, u64)],
                    sections: &'a [trace::SectionAt],
                    end: usize,
                    dests: Vec<(usize, usize, &'a mut [u8])>,
                },
            }
            let mut rest: &mut [u8] = buf;
            let mut cursor = 0usize;
            let mut work: Vec<Work<'_>> = Vec::with_capacity(tasks.len());
            for task in &tasks {
                match task {
                    StagedEncode::Single {
                        uc,
                        channel,
                        base,
                        sections,
                        at,
                        len,
                    } => {
                        let skip = at - cursor;
                        let (_, after) = rest.split_at_mut(skip);
                        let (dst, tail) = after.split_at_mut(*len);
                        work.push(Work::Single {
                            uc,
                            channel: *channel,
                            base: *base,
                            sections,
                            dst,
                        });
                        rest = tail;
                        cursor = at + len;
                    }
                    StagedEncode::Pieces {
                        uc,
                        at_map,
                        sections,
                        end,
                        dests,
                    } => {
                        let mut slices = Vec::with_capacity(dests.len());
                        for &(start, e, at, len) in dests {
                            let skip = at - cursor;
                            let (_, after) = rest.split_at_mut(skip);
                            let (dst, tail) = after.split_at_mut(len);
                            slices.push((start, e, dst));
                            rest = tail;
                            cursor = at + len;
                        }
                        work.push(Work::Pieces {
                            uc,
                            at_map,
                            sections,
                            end: *end,
                            dests: slices,
                        });
                    }
                }
            }
            let run = |item: Work<'_>| match item {
                Work::Single {
                    uc,
                    channel,
                    base,
                    sections,
                    dst,
                } => {
                    trace::encode_region(uc, &|off| (channel, base + off), sections, dst);
                    if flip && !dst.is_empty() {
                        dst[0] ^= 0x80;
                    }
                }
                Work::Pieces {
                    uc,
                    at_map,
                    sections,
                    end,
                    dests,
                } => {
                    let place = |off: u64| {
                        let &(channel, base, start, _) = at_map
                            .iter()
                            .find(|&&(_, _, s, e)| s <= off && off < e)
                            .expect("every offset in a piece");
                        (channel, base + off - start)
                    };
                    let mut bytes = vec![0u8; end];
                    trace::encode_region(uc, &place, sections, &mut bytes);
                    for (start, e, dst) in dests {
                        let src = &bytes[start..e];
                        dst[..src.len()].copy_from_slice(src);
                        dst[src.len()..].fill(0);
                    }
                }
            };
            let threads = if work.len() > 1 && total_bytes >= (64 << 10) {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
                    .min(work.len())
            } else {
                1
            };
            if threads <= 1 {
                for item in work {
                    run(item);
                }
            } else {
                let queue = std::sync::Mutex::new(work.into_iter());
                std::thread::scope(|scope| {
                    for _ in 0..threads {
                        scope.spawn(|| {
                            while let Some(item) = queue.lock().unwrap().next() {
                                run(item);
                            }
                        });
                    }
                });
            }
        });
    }

    /// Queue what [`Session::store_stream`] and [`Session::store_program_words`] left in the
    /// staging ring: encode any deferred unit streams in parallel first, then queue one upload of
    /// every region by the card ([`tensor::host_bytes_upload_jobs`]), behind what is queued, with
    /// a barrier after it, as any upload. Nothing waits; the ring syncs only when it wraps onto it.
    pub(super) fn flush_trace_writes(
        &mut self,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        self.encode_pending(&mut pending.encodes);
        if pending.runs.is_empty() {
            return Ok(());
        }
        let runs = std::mem::take(&mut pending.runs);
        let placements = std::mem::take(&mut pending.placements);
        let pieces: u64 = runs
            .iter()
            .map(|r| r.len.div_ceil(tensor::HOST_BYTES_PIECE))
            .sum();
        let units = self.spread_for(pieces as usize);
        let jobs = tensor::host_bytes_upload_jobs(&runs, units);
        self.staging_busy = true;
        // From host memory, which is no tensor: the regions are only written.
        let mut desc = crate::graph::OpDesc::placed("store trace", [], []);
        desc.writes = (placements.iter().map(crate::graph::Declared::of)).collect();
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }
}
