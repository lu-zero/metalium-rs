//! The movers' and roles' own counters and logs, read from the tiles' L1.

use tt_device::{Device, Transport, TransportError};
use tt_isa::noc::{Noc0, NocCoord};

use super::Session;
use crate::runtime::RunError;
use crate::tensor::TensorError;

/// Host-side ownership region and batch counts since opening.
#[derive(Clone, Debug, Default)]
pub struct DataflowStats {
    pub regions: u64,
    pub batches: u64,
    /// Slot reuses that waited only for the earlier batch's pack, so the
    /// gather overlapped NC writing it out.
    pub pack_waits: u64,
    /// Slot reuses that waited for NC's release: the gather lands on what an
    /// earlier scatter reads, or its footprint is not modelled.
    pub release_waits: u64,
    /// Packets of standalone transfers (no kernel): B reads, NC writes.
    pub transfer_packets: u64,
}

/// A best-effort snapshot; input/output are received and consumed page counts.
/// Waits are ordered B, T0, T1, T2, NC. Counts wrap modulo 2^16.
#[derive(Clone, Debug, Default)]
pub struct DataflowProgress {
    pub input: [u16; 2],
    pub output: [u16; 2],
    pub abort: u32,
    pub roles: [u32; 3],
    pub waits: [u32; 5],
}

/// [`crate::dm::PEER_WATCH`] on ttsim while [`Session::settle_after_refusal`] waits, in
/// simulated cycles: a unit that moved none of its words in as long has stopped. Silicon's 20 ms
/// is some 27M cycles; one pair's block on ttsim can outlast 1M.
pub(super) const SETTLE_CYCLES: u64 = 5_000_000;

/// The events unit stream `uc`'s entries `range` could stamp in the profile mode, at most, in
/// [`crate::profile_mode::Detail::Ops`], `Full` and `Pipeline`: three a stamped entry (its begin and end and a
/// `KICK` or `ROLES_DONE` inside), and for a `PAIR_CALL`, its reader section's entries (B runs them;
/// NC, which runs the writer's, does not stamp). B also stamps each fetch of a chunk of the stream
/// or of a reader section and the chunk's patch, an outer chunk's read ahead, a pair's start, its
/// read ahead and its wait for its writer, and each prefetch `WAIT`
/// (`tt_isa::dm::trace_mode::FETCH`, `PATCH`, `READ_AHEAD`, `PAIR_START`, `WRITER_WAIT`,
/// `PREFETCH_WAIT`): two events each, and `range` may touch one chunk more than it fills. A prefetch `GATHER` adds its two `READ_BYTES` marks
/// (`crate::profile_mode::PREFETCH_MARKS`), here though the second may fall under a later op.
/// `Pipeline` stamps as `Ops` does and one base after a kernel
/// ([`crate::profile_mode::ProfileOptions::stamps`]), and logs its batch tables in B's batch log:
/// a header and the roles' run totals a kernel and six words a batch, one input `CB` reserve each,
/// charged to the window at the log's rate ([`crate::profile_mode::batch_log_cost`]).
/// Empty RISCV NC's entry log (`tt_isa::dm::nc_log`) on `tile` and disarm it, with no counter
/// table (`tt_isa::dm::nc_counters`: L1 outlives a process, so a stale one is never taken up).
pub(super) fn clear_nc_log<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<(), TransportError> {
    dev.write32(window, tile, tt_isa::dm::nc_counters::GENERATION, 0)?;
    dev.write32(window, tile, tt_isa::dm::nc::LOG, 0)?;
    dev.write32(window, tile, tt_isa::dm::nc::LOG + 4, 0)?;
    dev.write32(window, tile, tt_isa::dm::Mover::NC.at(tt_isa::dm::TRACE), 0)
}

/// Read B's rows (`tt_isa::dm::b_totals`) and empty the table.
pub(super) fn take_totals<T: Transport>(
    dev: &mut Device<T>,
    w: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<crate::profile_mode::waits::UnitRows, TransportError> {
    use tt_isa::dm::{b_totals as bt, BATCH_LOG};
    let mut head = [0u8; 8];
    dev.read(w, tile, BATCH_LOG, &mut head)?;
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (used, lost) = (word(&head[..4]).min(bt::ROWS), word(&head[4..]));
    if used == 0 && lost == 0 {
        return Ok(Default::default());
    }
    let mut bytes = vec![0u8; (used * bt::ROW_WORDS * 4) as usize];
    dev.read(w, tile, bt::row(0), &mut bytes)?;
    dev.write(w, tile, BATCH_LOG, &[0; 8])?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(word).collect();
    Ok(crate::profile_mode::waits::UnitRows {
        rows: crate::profile_mode::waits::Row::parse(&words),
        lost,
    })
}

/// Give `tile`'s RISCV NC the counter table it samples at each logged pair
/// (`tt_isa::dm::nc_counters`): the table, then its generation, which NC takes up at its next
/// sample. Every unit with a mover gets it, at the profile's start or as the unit starts during it.
pub(super) fn write_counter_table<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
    table: &crate::profile_mode::CounterTable,
    generation: u32,
) -> Result<(), TransportError> {
    // NC reads generation 0 as no table: one written under it would never be sampled.
    if generation == 0 {
        return Err(TransportError::Hazard {
            address: tt_isa::dm::nc_counters::GENERATION,
            reason: "a counter table's generation is never 0: NC would take up none",
        });
    }
    let base = tt_isa::dm::nc_counters::COUNTS;
    for (i, w) in table.words().into_iter().enumerate() {
        dev.write32(window, tile, base + 4 * i as u64, w)?;
    }
    dev.write32(window, tile, tt_isa::dm::nc_counters::LOADED, 0)?;
    dev.write32(
        window,
        tile,
        tt_isa::dm::nc_counters::GENERATION,
        generation,
    )
}

/// RISCV NC's entry log on `tile` (`tt_isa::dm::nc_log`): its record words and the records it
/// lost, read and emptied for the next. Read while NC is between lists (after a sync).
pub(super) fn take_nc_log<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<(Vec<u32>, u32), TransportError> {
    use tt_isa::dm::{nc, nc_log};
    let used = dev
        .read32(window, tile, nc::LOG)?
        .min(nc::LOG_WORDS - nc_log::HEADER_WORDS);
    let lost = dev.read32(window, tile, nc::LOG + 4)?;
    if used == 0 && lost == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut bytes = vec![0u8; used as usize * 4];
    if used > 0 {
        let at = nc::LOG + 4 * u64::from(nc_log::HEADER_WORDS);
        dev.read(window, tile, at, &mut bytes)?;
    }
    dev.write32(window, tile, nc::LOG, 0)?;
    dev.write32(window, tile, nc::LOG + 4, 0)?;
    let log = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    Ok((log, lost))
}

/// The words RISCV NC's entry log (`tt_isa::dm::nc_log`) takes for a writer section run as its
/// trace chunks, as the firmware logs it: a record an entry, but one for a run of a tag that
/// coalesces; a settle before the first entry after a multicast run; and an anchor (two words), a
/// settle and an end a chunk.
pub(super) fn nc_log_words(writer: &[[u32; 8]]) -> u32 {
    use tt_isa::dm::{nc_log, op, MCAST_RUN_ACKS, TRACE_CHUNK_ENTRIES};
    let settle = nc_log::tag(nc_log::SETTLE, 0);
    let mut words = 0u32;
    let mut last = None;
    let mut run = false;
    let mut i = 0;
    while i < writer.len() {
        if i % TRACE_CHUNK_ENTRIES as usize == 0 {
            words += 4;
            (last, run) = (None, false);
        }
        let w = &writer[i];
        let tag = nc_log::tag_for(w);
        let of_run = w[0] == op::WRITE_L1_MCAST && w[6] == MCAST_RUN_ACKS;
        if run && !of_run {
            words += 1;
            last = Some(settle);
        }
        if !(last == Some(tag) && nc_log::coalesces(tag)) {
            words += 1;
        }
        (last, run) = (Some(tag), of_run);
        i += (tt_isa::dm::record::len(w[0])).max(1);
    }
    words
}

/// One role's batch table ([`Session::probe_batch_tables`]): its count, and the clock reads of
/// the batches it holds.
#[doc(hidden)]
pub type BatchTable = (u32, Vec<[u32; 3]>);

impl<T: Transport> Session<T> {
    pub fn dataflow_stats(&self) -> &DataflowStats {
        &self.dataflow
    }

    pub fn dataflow_progress(&mut self) -> Result<Vec<Option<DataflowProgress>>, TensorError> {
        let mut result = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let Some(resident) = unit.resident.as_ref().filter(|_| unit.nc.is_some()) else {
                result.push(None);
                continue;
            };
            let mut words = [0u32; 13];
            for (index, word) in words.iter_mut().enumerate() {
                *word = self.dev.read32(
                    resident.window(),
                    unit.tile,
                    tt_isa::dataflow::INPUT + index as u64 * 4,
                )?;
            }
            result.push(Some(DataflowProgress {
                input: [words[0] as u16, words[1] as u16],
                output: [words[2] as u16, words[3] as u16],
                abort: words[4],
                roles: [words[5], words[6], words[7]],
                waits: [words[8], words[9], words[10], words[11], words[12]],
            }));
        }
        Ok(result)
    }

    /// Every unit's NC waits since they were last taken, in tile cycles, in
    /// `tt_isa::dataflow::NcWait` order (`DataMover::take_nc_waits`), and zeroed: what B's
    /// waits for its writer core are made of. Counted only by firmware built with the profile
    /// feature; zeros otherwise. Waits for what is queued first. Dev-facing.
    #[doc(hidden)]
    pub fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TensorError> {
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for u in 0..self.units.len() {
            let Session { dev, units, .. } = self;
            let unit = &units[u];
            let waits = match (unit.resident.as_ref(), unit.nc.as_ref()) {
                (Some(r), Some(nc)) => nc.take_nc_waits(dev, r.window())?.unwrap_or_default(),
                _ => [0; 8],
            };
            out.push(waits);
        }
        Ok(out)
    }

    /// Have every started unit's NC log its writer sections (`tt_isa::dm::nc_log`) with no profile
    /// running, or stop: B's trace word holds only `trace_mode::NC_LOG`, so B stamps nothing and
    /// arms NC's log for every pair. Each log starts empty. Only a `profile` image logs; refused
    /// while a profile runs. Dev-facing: the NC log's ttsim gate.
    #[doc(hidden)]
    pub fn probe_nc_log(&mut self, on: bool) -> Result<(), TensorError> {
        self.sync()?;
        if self.profiling.is_some() {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: tt_isa::dm::TRACE,
                    reason: "a profile is running: its detail owns the trace word",
                },
            )));
        }
        let word = if on {
            tt_isa::dm::trace_mode::NC_LOG
        } else {
            0
        };
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                clear_nc_log(dev, r.window(), unit.tile)?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, word)?;
            }
        }
        Ok(())
    }

    /// Set (`Some`) or clear the counter table every started unit's NC samples at each pair its
    /// entry log is armed for ([`tt_isa::dm::nc_counters`], [`Session::probe_nc_log`], which
    /// clears it too); returns the generation NC will take it up as. Refused while a profile runs,
    /// whose options own the table. Dev-facing: the counters' ttsim gate.
    #[doc(hidden)]
    pub fn probe_counter_table(
        &mut self,
        table: Option<&crate::profile_mode::CounterTable>,
    ) -> Result<u32, TensorError> {
        match table {
            Some(t) => self.probe_counter_words(&t.words()),
            None => self.probe_counter_words(&[]),
        }
    }

    /// [`Session::probe_counter_table`] with the table's words as given, from
    /// `tt_isa::dm::nc_counters::COUNTS` on, unchecked: for the gate that shows NC refuses what
    /// the host would. Empty clears the table (generation 0).
    #[doc(hidden)]
    pub fn probe_counter_words(&mut self, words: &[u32]) -> Result<u32, TensorError> {
        use tt_isa::dm::nc_counters as c;
        self.sync()?;
        if self.profiling.is_some() {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: c::GENERATION,
                    reason: "a profile is running: its options own the counter table",
                },
            )));
        }
        if words.len() as u64 * 4 > c::LOADED - c::COUNTS {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: c::COUNTS,
                    reason: "more words than the counter table holds",
                },
            )));
        }
        self.probe_generation = self.probe_generation.wrapping_add(2) | 1;
        let generation = if words.is_empty() {
            0
        } else {
            self.probe_generation
        };
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                dev.write32(r.window(), unit.tile, c::GENERATION, 0)?;
                for (i, &w) in words.iter().enumerate() {
                    dev.write32(r.window(), unit.tile, c::COUNTS + 4 * i as u64, w)?;
                }
                dev.write32(r.window(), unit.tile, c::LOADED, 0)?;
                dev.write32(r.window(), unit.tile, c::REFUSED, 0)?;
                dev.write32(r.window(), unit.tile, c::GENERATION, generation)?;
            }
        }
        Ok(generation)
    }

    /// Every unit's `(LOADED, REFUSED)` ([`tt_isa::dm::nc_counters`]): the generation its NC took
    /// up last and what it refused of it; `(0, 0)` for a unit not started. Dev-facing.
    #[doc(hidden)]
    pub fn probe_counter_status(&mut self) -> Result<Vec<(u32, u32)>, TensorError> {
        use tt_isa::dm::nc_counters as c;
        self.sync()?;
        let Session { dev, units, .. } = self;
        let mut out = Vec::with_capacity(units.len());
        for unit in units.iter() {
            out.push(match (unit.resident.as_ref(), unit.mover.as_ref()) {
                (Some(r), Some(_)) => (
                    dev.read32(r.window(), unit.tile, c::LOADED)?,
                    dev.read32(r.window(), unit.tile, c::REFUSED)?,
                ),
                _ => (0, 0),
            });
        }
        Ok(out)
    }

    /// Every unit's NC entry log since it was last taken (`tt_isa::dm::nc_log`), after what is
    /// queued: its record words and the records it lost, and emptied. Dev-facing.
    #[doc(hidden)]
    pub fn probe_take_nc_logs(&mut self) -> Result<Vec<(Vec<u32>, u32)>, TensorError> {
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            out.push(match unit.resident.as_ref() {
                Some(r) => take_nc_log(dev, r.window(), unit.tile)?,
                None => (Vec::new(), 0),
            });
        }
        Ok(out)
    }

    /// Have every started unit's T0 and T2 keep their batch tables (`mailbox::BATCH_TIMES`) with
    /// no profile running, or stop. With no profile the mover never stamps or clears them, so each
    /// holds its last streamed run's batches for [`Session::probe_batch_tables`]. Only a `profile`
    /// image's roles keep them. Dev-facing: the pipeline detail's ttsim gate.
    #[doc(hidden)]
    pub fn probe_keep_batch_tables(&mut self, on: bool) {
        for unit in &mut self.units {
            if let Some(r) = unit.resident.as_mut() {
                r.set_batch_tables(on);
            }
        }
    }

    /// Every unit's T0 and T2 batch tables (`mailbox::BATCH_TIMES`), after what is queued: each
    /// role's batch count and the clock reads of the batches its table holds. Dev-facing.
    #[doc(hidden)]
    pub fn probe_batch_tables(&mut self) -> Result<Vec<[BatchTable; 2]>, TensorError> {
        use tt_isa::mailbox::{role::Mailbox, BATCH_TIMES_MAX, BATCH_TIME_WORDS};
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let Some(r) = unit.resident.as_ref() else {
                out.push([(0, Vec::new()), (0, Vec::new())]);
                continue;
            };
            let mut roles = [(0, Vec::new()), (0, Vec::new())];
            for (slot, role) in roles.iter_mut().zip([0, 2]) {
                let mb = Mailbox::of(role);
                let count = self.dev.read32(r.window(), unit.tile, mb.batch_count())?;
                let mut times = Vec::new();
                for b in 0..count.min(BATCH_TIMES_MAX) {
                    let mut t = [0u32; 3];
                    for (k, w) in t.iter_mut().enumerate().take(BATCH_TIME_WORDS as usize) {
                        *w = self
                            .dev
                            .read32(r.window(), unit.tile, mb.batch_time(b, k as u32))?;
                    }
                    times.push(t);
                }
                *slot = (count, times);
            }
            out.push(roles);
        }
        Ok(out)
    }

    /// Every unit's three roles' totals for their last run (`mailbox::ROLE_TOTAL_WORDS` each:
    /// push, drain, words, wait, retire; `crate::profile_mode::RoleTotals`), after what is queued.
    /// A `profile` image's roles keep them where batch tables are kept
    /// ([`Session::probe_keep_batch_tables`]); otherwise each writes zeros. Dev-facing: the
    /// kernel meter's ttsim gate.
    #[doc(hidden)]
    pub fn probe_role_totals(
        &mut self,
    ) -> Result<Vec<[[u32; tt_isa::mailbox::ROLE_TOTAL_WORDS as usize]; 3]>, TensorError> {
        use tt_isa::mailbox::{role::Mailbox, ROLE_TOTAL_WORDS};
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let mut roles = [[0u32; ROLE_TOTAL_WORDS as usize]; 3];
            if let Some(r) = unit.resident.as_ref() {
                for (t, totals) in roles.iter_mut().enumerate() {
                    let mb = Mailbox::of(t as u32);
                    for (k, w) in totals.iter_mut().enumerate() {
                        *w = self
                            .dev
                            .read32(r.window(), unit.tile, mb.role_total(k as u32))?;
                    }
                }
            }
            out.push(roles);
        }
        Ok(out)
    }
}
