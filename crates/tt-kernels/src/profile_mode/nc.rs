//! What the writer core, NC, waited for and counted in a streamed pair.

#[cfg(doc)]
use super::splice_nc_log;

/// What RISCV NC did on one unit for one op, from its entry log (`tt_isa::dm::nc_log`,
/// [`splice_nc_log`]), in tile cycles: each record's entry lasts until the next record. On a
/// multicast sender (`tile_op::multicast`) a strip is a transfer wait (its B's gather done), a wait
/// for its readers' frees, the multicast, its acknowledgements, the ready word raised and copied,
/// and the transfer's pop; its own results are an output wait (its T2's push), a write and a pop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NcStats {
    /// Records the log kept, and those it lost (it was full: the op's NC time is short by theirs).
    pub records: u64,
    pub lost: u64,
    /// Transfer batches NC took from B (the transfer stream's waits): a multicast sender's strips,
    /// or a plain transfer's tiles.
    pub strips: u64,
    /// Output batches NC took from T2 (the output stream's waits).
    pub outputs: u64,
    /// Waiting for B's transfer batch: the strip's reads not landed.
    pub transfer_wait: u64,
    /// Popping a transfer batch (its writes drained first).
    pub transfer_pop: u64,
    /// Waiting for T2's output batch: the unit's own kernel behind.
    pub output_wait: u64,
    /// Popping an output batch (its writes drained first).
    pub output_pop: u64,
    /// `WAIT_CREDIT`s: a sender waiting for its readers' frees.
    pub credit_wait: u64,
    /// `CREDIT`s: raising a credit word (after the requests before it completed).
    pub credit: u64,
    /// Issuing a multicast run's requests.
    pub multicast: u64,
    /// Counting a multicast run's acknowledgements.
    pub settle: u64,
    /// Lone multicasts: a credit word's copy into readers.
    pub copy: u64,
    /// Writes: an output's scatter, `WRITE`, `WRITE_L1`.
    pub write: u64,
    /// Any other entry, and a list's start.
    pub other: u64,
    /// Between lists: from a list's end to the next list's start.
    pub idle: u64,
    /// The tile's counters over its pairs, where a table was set ([`NcCounts`]).
    pub counters: NcCounts,
}

/// What a tile's counters counted over one unit's pairs of one op ([`tt_isa::dm::nc_counters`]):
/// NC read them as it took each pair and once the pair's writes had landed. Sums over pairs (and,
/// added, over units and replays), each read's in the table's order; the greatest distances seen
/// from B's own stamps of the same pair, which say how well the samples bound the op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NcCounts {
    /// Pairs sampled at both ends.
    pub pairs: u64,
    /// Samples whose other end was not in the log (it was full, or the window cut the pair).
    pub unpaired: u64,
    /// NC's clock from each pair's first sample to its last.
    pub cycles: u64,
    /// The reads' differences, each over its pair (as `u32`s, which wrap).
    pub deltas: [u64; tt_isa::dm::nc_counters::MAX_READS as usize],
    /// The most cycles from B's stamp of a pair's start (its begin) to NC's first sample of it.
    pub begin_after: Option<u64>,
    /// The most cycles from NC's last sample of a pair to the end of B's stamped wait for it: B's
    /// lag in seeing NC done, not a miss. NC samples last immediately before it publishes `DONE`
    /// (the mover's `nc_pair_done`), so the end sample is NC's own end by construction; B sees
    /// `DONE` at its next poll, which can follow a turn of pumping its prefetch.
    pub end_before: Option<u64>,
    /// Pairs whose first sample lies more than [`COUNTER_MISS_CYCLES`] after B's start of the pair:
    /// NC took it up late, so its counts may begin with what ran before.
    pub misses: u64,
    /// The most any pair lost to NC's late start, in millionths of the pair's window (its cycles
    /// from B's start to NC's last sample): the most a share undercounts the op's own start by.
    pub lost_ppm: u64,
    /// Units with a pair sampled at both ends (1 for one unit's op; added, over units and replays).
    pub units: u64,
}

impl NcCounts {
    /// One unit's samples on one op, `(kind, time, values)` in order, with B's stamps of each pair's
    /// start and of each of its waits for its writer's end.
    pub fn of(samples: &[(u32, u64, Vec<u32>)], starts: &[u64], writer_ends: &[u64]) -> NcCounts {
        use tt_isa::dm::nc_counters::{BEGIN, END_KIND};
        let mut c = NcCounts::default();
        let mut open: Option<(u64, &[u32])> = None;
        // A stamp is the pair's own only if it follows the sample before.
        let mut since = 0;
        // The open pair's begin bound.
        let mut begun = 0;
        for (kind, t, v) in samples {
            let after = since;
            since = *t;
            match *kind {
                BEGIN => {
                    c.unpaired += u64::from(open.is_some());
                    open = Some((*t, v));
                    begun = 0;
                    if let Some(&s) = starts.iter().rev().find(|&&s| s <= *t && s > after) {
                        c.begin_after = c.begin_after.max(Some(t - s));
                        begun = t - s;
                    }
                }
                END_KIND => {
                    let Some((b, before)) = open.take().filter(|(_, b)| b.len() == v.len()) else {
                        c.unpaired += 1;
                        continue;
                    };
                    c.pairs += 1;
                    c.cycles += t.saturating_sub(b);
                    for (d, (&x, &y)) in c.deltas.iter_mut().zip(before.iter().zip(v)) {
                        *d += u64::from(y.wrapping_sub(x));
                    }
                    let next = samples
                        .iter()
                        .map(|s| s.1)
                        .find(|&s| s > *t)
                        .unwrap_or(u64::MAX);
                    if let Some(&w) = writer_ends.iter().find(|&&w| w >= *t && w < next) {
                        c.end_before = c.end_before.max(Some(w - t));
                    }
                    c.misses += u64::from(begun > COUNTER_MISS_CYCLES);
                    let window = begun + t.saturating_sub(b);
                    c.lost_ppm = c.lost_ppm.max(begun * 1_000_000 / window.max(1));
                }
                _ => {}
            }
        }
        c.unpaired += u64::from(open.is_some());
        c.units = u64::from(c.pairs > 0);
        c
    }

    pub fn add(&mut self, o: &NcCounts) {
        self.pairs += o.pairs;
        self.unpaired += o.unpaired;
        self.cycles += o.cycles;
        for (d, x) in self.deltas.iter_mut().zip(o.deltas) {
            *d += x;
        }
        self.begin_after = self.begin_after.max(o.begin_after);
        self.end_before = self.end_before.max(o.end_before);
        self.misses += o.misses;
        self.lost_ppm = self.lost_ppm.max(o.lost_ppm);
        self.units += o.units;
    }
}

impl NcStats {
    /// One unit's records on one op, `(tag, time)` in order, and the records its log lost.
    pub fn of(records: &[(u32, u64)], lost: u64) -> NcStats {
        use tt_isa::dataflow::{Action, Stream};
        use tt_isa::dm::nc_log as l;
        let mut s = NcStats {
            records: records.len() as u64,
            lost,
            ..NcStats::default()
        };
        for (i, &(tag, t)) in records.iter().enumerate() {
            let arg = l::arg(tag);
            let (stream, action) = (Stream::decode(arg >> 2), Action::decode(arg & 3));
            if l::kind(tag) == l::CB && action == Some(Action::Wait) {
                match stream {
                    Some(Stream::Transfer) => s.strips += 1,
                    Some(Stream::Output) => s.outputs += 1,
                    _ => {}
                }
            }
            let Some(&(_, next)) = records.get(i + 1) else {
                continue;
            };
            let d = next.saturating_sub(t);
            let to = match (l::kind(tag), stream, action) {
                (l::CB, Some(Stream::Transfer), Some(Action::Wait)) => &mut s.transfer_wait,
                (l::CB, Some(Stream::Transfer), _) => &mut s.transfer_pop,
                (l::CB, Some(Stream::Output), Some(Action::Wait)) => &mut s.output_wait,
                (l::CB, Some(Stream::Output), _) => &mut s.output_pop,
                (l::WAIT_CREDIT, ..) => &mut s.credit_wait,
                (l::CREDIT, ..) => &mut s.credit,
                (l::MCAST, ..) if arg == 0 => &mut s.multicast,
                (l::MCAST, ..) => &mut s.copy,
                (l::SETTLE, ..) => &mut s.settle,
                (l::WRITE, ..) => &mut s.write,
                (l::END, ..) => &mut s.idle,
                _ => &mut s.other,
            };
            *to += d;
        }
        s
    }

    /// NC's time inside its lists.
    pub fn busy(&self) -> u64 {
        self.transfer_wait
            + self.transfer_pop
            + self.output_wait
            + self.output_pop
            + self.credit_wait
            + self.credit
            + self.multicast
            + self.settle
            + self.copy
            + self.write
            + self.other
    }

    pub fn add(&mut self, o: &NcStats) {
        self.records += o.records;
        self.lost += o.lost;
        self.strips += o.strips;
        self.outputs += o.outputs;
        self.transfer_wait += o.transfer_wait;
        self.transfer_pop += o.transfer_pop;
        self.output_wait += o.output_wait;
        self.output_pop += o.output_pop;
        self.credit_wait += o.credit_wait;
        self.credit += o.credit;
        self.multicast += o.multicast;
        self.settle += o.settle;
        self.copy += o.copy;
        self.write += o.write;
        self.other += o.other;
        self.idle += o.idle;
        self.counters.add(&o.counters);
    }
}

/// A pair whose first sample lies further than this after B's start of the pair, in cycles, is a
/// miss ([`NcCounts::misses`]): its counts may hold another op's. Above NC's ordinary pick-up of a
/// pair, which takes 300-450 cycles (B arms the log, NC polls for it: 215,075 of 215,284 pairs over
/// 300 and none over 452 in a Qwen4 chunk, `1797821426`), so a miss is a pair taken up late.
pub const COUNTER_MISS_CYCLES: u64 = 1_000;
