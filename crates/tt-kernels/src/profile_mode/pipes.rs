//! A streamed pair's batches on one unit, from core B's credits and the roles' batch tables.

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;

use super::attribute::mover;
use super::barriers::UnitBarrier;
use super::logs::CROSS_CORE_SLACK;
use super::nc::{NcCounts, NcStats};
use crate::profile::Event;

#[cfg(doc)]
use super::{splice_batch_log, unit_times, Detail, PUSH_BOUND_CYCLES_A_WORD};

/// One batch of a streamed pair on one unit ([`unit_pipes`]): when each step of it happened, in
/// tile cycles on the unit's own clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    /// B began its input reserve: it wanted a slot for the batch.
    pub reserve: u64,
    /// The reserve returned: a slot was free (T0 had popped the batch that held it).
    pub granted: u64,
    /// B began its input push: the gather had issued the batch's last read (each waited for room
    /// under the stream's in-flight cap, so the earlier ones have landed).
    pub issued: u64,
    /// The push returned: the batch's reads had landed, and T0 may see it.
    pub landed: u64,
    /// T0 entering its input wait, the wait returning, and its pop (the batch unpacked).
    pub t0: [u64; 3],
    /// T2 entering its output reserve, the reserve returning, and its push (the batch packed).
    pub t2: [u64; 3],
    /// On a unit that hands what it reads to its NC to send on (a multicast sender,
    /// `tile_op::multicast`): B's transfer-stream reserve inside the batch, its begin and end, and
    /// its push, begin and end. The reserve waits for NC to free a half; the gather runs from its
    /// end to the push's begin. All zero on a unit that does not.
    pub transfer: [u64; 4],
    /// B's credit waits (`WAIT_CREDIT`) inside the batch, in cycles: a reader waiting for the
    /// strips its senders multicast.
    pub credit_wait: u64,
    /// B's credits (`CREDIT`) inside the batch, in cycles: a reader freeing its half for a sender.
    pub credit: u64,
    /// The run's role totals, on its last batch only ([`RoleTotals`]); zero on the others.
    pub roles: RoleTotals,
}

/// One streamed run's totals for each role, T0, T1 and T2 (`tt_isa::mailbox::ROLE_TOTAL_WORDS`,
/// from B's batch log record), in cycles, to within 64. What tells a role's feed from the
/// backpressure on it: its pushing a word ([`RoleTotals::cycles_a_word`]) near the runner's own
/// rate ([`PUSH_BOUND_CYCLES_A_WORD`]) is the core's cost a word, which fused code or the `MOP`
/// would cut; far above it, the pushes stalled on a full instruction FIFO behind a busy unit or a
/// semaphore, which they would not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleTotals {
    /// Pushing instruction words.
    pub push: [u64; 3],
    /// After pushing, waiting for the coprocessor to retire them (each batch's drain).
    pub drain: [u64; 3],
    /// The words pushed (fused code's not counted).
    pub words: [u64; 3],
    /// Waiting on the stream before a batch: T0's input wait, T2's output reserve; T1's is 0.
    pub wait: [u64; 3],
    /// Retiring each batch in lockstep with the other roles (the firmware's `Turns::meet`).
    pub retire: [u64; 3],
}

impl RoleTotals {
    /// From a record's tail: [`tt_isa::mailbox::ROLE_TOTAL_WORDS`] a role, T0's first.
    pub fn from_words(v: &[u64]) -> Self {
        let n = tt_isa::mailbox::ROLE_TOTAL_WORDS as usize;
        let mut r = Self::default();
        for t in 0..3 {
            let at = |k: usize| v.get(n * t + k).copied().unwrap_or(0);
            r.push[t] = at(0);
            r.drain[t] = at(1);
            r.words[t] = at(2);
            r.wait[t] = at(3);
            r.retire[t] = at(4);
        }
        r
    }

    pub fn add(&mut self, o: &RoleTotals) {
        for t in 0..3 {
            self.push[t] += o.push[t];
            self.drain[t] += o.drain[t];
            self.words[t] += o.words[t];
            self.wait[t] += o.wait[t];
            self.retire[t] += o.retire[t];
        }
    }

    /// Role `t`'s pushing a word, cycles; `None` if it pushed nothing counted.
    pub fn cycles_a_word(&self, t: usize) -> Option<f64> {
        (self.words[t] > 0).then(|| self.push[t] as f64 / self.words[t] as f64)
    }

    /// Whether any role measured anything (an image or a run that kept no totals has none).
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

impl Batch {
    /// B's reads of the batch: from its grant to their landing.
    pub fn read(&self) -> (u64, u64) {
        (self.granted, self.landed)
    }

    /// The batch's kernel: from T0 seeing it to T2 pushing it.
    pub fn kernel(&self) -> (u64, u64) {
        (self.t0[1], self.t2[2])
    }

    /// Whether B handed the batch's reads to its NC to send on ([`Batch::transfer`]).
    pub fn sent(&self) -> bool {
        self.transfer[1] != 0
    }
}

/// One unit's share of one op in a replay, from its streamed batches ([`unit_pipes`]), in tile
/// cycles. B's figures (`ring`, `issue`, `land`) and the roles' (`starve`, `kernel`, `out_wait`)
/// run on different cores at once, so the shares of `work` do not sum to one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    pub batches: u64,
    /// From the unit's previous barrier's release to its arrival at the op's.
    pub work: u64,
    /// Before the first batch's reserve: the op's control and anything before its pair.
    pub head: u64,
    /// B waiting for a slot ([`Batch::reserve`] to `granted`): its next reads not issued, the
    /// ring full of batches T0 had not popped.
    pub ring: u64,
    /// B running the gather (`granted` to `issued`): issuing the batch's reads, each waiting for
    /// room under the stream's in-flight cap (`dm::STREAM_CAP`), so most of the reads' flight is
    /// here, not in `land`.
    pub issue: u64,
    /// B waiting for the batch's last reads to land (`issued` to `landed`).
    pub land: u64,
    /// T0 waiting for a batch's data (its input wait).
    pub starve: u64,
    /// The batches' kernels, T0 seeing each to T2 pushing it ([`Batch::kernel`]).
    pub kernel: u64,
    /// T2 waiting for an output slot: NC behind on its writes.
    pub out_wait: u64,
    /// After the last batch's push to the barrier: the kernels' wait, NC's last writes.
    pub tail: u64,
    /// Reads in flight while a kernel ran: the overlap of the batches' [`Batch::read`] and
    /// [`Batch::kernel`] intervals.
    pub overlap: u64,
    /// From the first batch's grant to the last batch's push.
    pub pipe: u64,
    /// `pipe` had every batch's reads overlapped the kernel before (`r0 + Σ max(r_i, k_(i-1)) +
    /// k_last`): what a deeper ring could reach at the same read and kernel times.
    pub ideal: u64,
    /// Batches B handed to its NC to send on ([`Batch::sent`]): a multicast sender's strips.
    pub sent: u64,
    /// B waiting for a transfer half (NC still sending the strip before last), summed over the
    /// sent batches.
    pub transfer_ring: u64,
    /// B's gather of a sent batch, from its transfer reserve's end to its push's begin: the strip's
    /// GDDR reads issued.
    pub gather: u64,
    /// B's transfer push: waiting for the strip's reads to land.
    pub transfer_land: u64,
    /// B's credit waits inside its batches ([`Batch::credit_wait`]): a reader waiting for strips.
    pub credit_wait: u64,
    /// B's credits inside its batches ([`Batch::credit`]).
    pub credit: u64,
    /// The unit's NC on the op ([`NcStats`]), when its log was kept.
    pub nc: NcStats,
    /// The roles' totals over the op's runs on the unit ([`RoleTotals`]).
    pub roles: RoleTotals,
    /// Each batch's T0 pop to its T2 push, summed: how long a batch's input half outlives its
    /// consumption while its outputs pack (roadmap W2's (2): a gather guarded by the half's
    /// consumption, not its packing, would start this much earlier).
    pub packing_tail: u64,
}

impl PipeStats {
    /// A unit's batches for an op it worked on from `since` to `arrive`.
    pub fn of(since: u64, arrive: u64, batches: &[Batch]) -> PipeStats {
        let (Some(first), Some(last)) = (batches.first(), batches.last()) else {
            return PipeStats {
                work: arrive.saturating_sub(since),
                ..Default::default()
            };
        };
        let len = |(a, b): (u64, u64)| b.saturating_sub(a);
        let mut s = PipeStats {
            batches: batches.len() as u64,
            work: arrive.saturating_sub(since),
            head: first.reserve.saturating_sub(since),
            tail: arrive.saturating_sub(last.t2[2]),
            pipe: last.t2[2].saturating_sub(first.granted),
            ..Default::default()
        };
        let mut ideal = len(first.read());
        for (i, b) in batches.iter().enumerate() {
            s.ring += b.granted.saturating_sub(b.reserve);
            s.issue += b.issued.saturating_sub(b.granted);
            s.land += b.landed.saturating_sub(b.issued);
            s.starve += b.t0[1].saturating_sub(b.t0[0]);
            s.kernel += len(b.kernel());
            s.out_wait += b.t2[1].saturating_sub(b.t2[0]);
            if b.sent() {
                let t = b.transfer;
                s.sent += 1;
                s.transfer_ring += t[1].saturating_sub(t[0]);
                s.gather += t[2].saturating_sub(t[1]);
                s.transfer_land += t[3].saturating_sub(t[2]);
            }
            s.credit_wait += b.credit_wait;
            s.credit += b.credit;
            s.roles.add(&b.roles);
            s.packing_tail += b.t2[2].saturating_sub(b.t0[2]);
            if i > 0 {
                ideal += len(b.read()).max(len(batches[i - 1].kernel()));
            }
            for k in batches {
                let (r, q) = (b.read(), k.kernel());
                s.overlap += r.1.min(q.1).saturating_sub(r.0.max(q.0));
            }
        }
        s.ideal = ideal + len(last.kernel());
        s
    }

    /// These stats with the unit's NC on the op.
    pub fn with_nc(self, nc: NcStats) -> PipeStats {
        PipeStats { nc, ..self }
    }

    /// Whether the unit sent strips on the op: B handed batches to NC to send, or NC multicast.
    /// (NC's transfer waits alone do not say so: a plain transfer takes them too.)
    pub fn sender(&self) -> bool {
        self.sent > 0 || self.nc.multicast > 0
    }

    pub fn add(&mut self, o: &PipeStats) {
        self.batches += o.batches;
        self.work += o.work;
        self.head += o.head;
        self.ring += o.ring;
        self.issue += o.issue;
        self.land += o.land;
        self.starve += o.starve;
        self.kernel += o.kernel;
        self.out_wait += o.out_wait;
        self.tail += o.tail;
        self.overlap += o.overlap;
        self.pipe += o.pipe;
        self.ideal += o.ideal;
        self.sent += o.sent;
        self.transfer_ring += o.transfer_ring;
        self.gather += o.gather;
        self.transfer_land += o.transfer_land;
        self.credit_wait += o.credit_wait;
        self.credit += o.credit;
        self.nc.add(&o.nc);
        self.roles.add(&o.roles);
        self.packing_tail += o.packing_tail;
    }
}

/// One unit's batches on one op: `(unit, since, arrive, batches, nc)`, on the unit's clock (`since`
/// its previous barrier's release, `arrive` its arrival at the op's), with its NC's log.
pub type UnitBatches = (u16, u64, u64, Vec<Batch>, NcStats);

/// One op's [`PipeStats`] in one replay: its slowest unit's (most `work`), and the sum over the
/// `units` that streamed batches for it; and of those, the units that sent strips
/// ([`PipeStats::sender`]): their slowest and their sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeSample {
    pub slowest: PipeStats,
    pub sum: PipeStats,
    pub units: u64,
    pub slowest_sender: PipeStats,
    pub senders: PipeStats,
    pub sender_units: u64,
}

/// Why [`unit_pipes`] could not tell a pair's batches, an index into [`UnitPipes::dropped`]: its
/// reader stamped fewer input credits than two a batch of its table, or more; its table was
/// truncated (more batches than `mailbox::BATCH_TIMES_MAX`) or its roles' counts differed; it was
/// not in B's batch log (the log was full); another table began before its times were all read;
/// or the join broke the credit protocol's order ([`in_protocol_order`]).
pub const DROP_REASONS: [&str; 7] = [
    "fewer credits",
    "more credits",
    "truncated",
    "mismatched",
    "not in the log",
    "interrupted",
    "disordered",
];

/// Whether a pair's joined batches keep the credit protocol's order, which they always do if the
/// join is right ([`CROSS_CORE_SLACK`] across cores): each core's own steps in turn; a batch
/// landed before T0 saw it, and T0 saw it before T2 pushed it; each batch's T0 and T2 began after
/// they finished the one before (every role retires a batch before the next).
pub fn in_protocol_order(batches: &[Batch]) -> bool {
    let slack = CROSS_CORE_SLACK;
    batches.iter().all(|b| {
        b.reserve <= b.granted
            && b.granted <= b.issued
            && b.issued <= b.landed
            && b.t0[0] <= b.t0[1]
            && b.t0[1] <= b.t0[2]
            && b.t2[0] <= b.t2[1]
            && b.t2[1] <= b.t2[2]
            && b.landed <= b.t0[1] + slack
            && b.t0[1] <= b.t2[2] + slack
            && (!b.sent()
                || (b.granted <= b.transfer[0]
                    && b.transfer.windows(2).all(|w| w[0] <= w[1])
                    && b.transfer[3] <= b.issued))
    }) && batches.windows(2).all(|w| {
        w[0].t0[2] <= w[1].t0[0] && w[0].t2[2] <= w[1].t2[0] && w[0].landed <= w[1].reserve
    })
}

/// What [`unit_pipes`] found on one unit in one replay: each op it streamed batches for, or whose
/// NC logged, as `(op, since, arrive, batches, nc)` on the unit's clock; and the pairs whose
/// batches it could not tell, by reason ([`DROP_REASONS`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitPipes {
    pub ops: Vec<(usize, u64, u64, Vec<Batch>, NcStats)>,
    /// Pairs told: their batches are in `ops`.
    pub told: u32,
    /// Bases the timestamper repeated ([`splice_batch_log`]), not pairs.
    pub repeats: u32,
    pub dropped: [u32; DROP_REASONS.len()],
    /// Of `dropped`, those within an op's work on the unit: `(op, pairs)`.
    pub dropped_ops: Vec<(usize, u32)>,
}

/// [`Detail::Pipeline`]: one replay's stamps on a unit whose barriers are `seq`, stamped within the
/// window `lo..hi` (as [`unit_times`]), as each op's streamed batches. A pair's reader stamps its
/// input credits as `CB` entries, a reserve then a push for each batch, after its `LAUNCH`; after
/// its kernel B logs the roles' batch tables, which [`splice_batch_log`] has put in the stream
/// (`Event::BatchTable`, then six `Event::BatchTime`s a batch: T0's three, then T2's) and which
/// pair with those credits in order. `None` if the barrier stamps and `seq` do not line up.
pub fn unit_pipes(
    events: &[TraceEvent],
    seq: &[UnitBarrier],
    lo: u32,
    hi: u32,
) -> Option<UnitPipes> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let Some(start) = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
    else {
        return Some(UnitPipes::default());
    };
    let words = tt_isa::mailbox::BATCH_TIME_WORDS as usize;
    use tt_isa::dataflow::{Action, Stream};
    let mut out = UnitPipes::default();
    // The current pair's input credits, `(begin, end)`; what B did inside each of its batches, from
    // the input reserve's end to the push's begin (`Batch::transfer`, `credit_wait`, `credit`, the
    // rest default); and the batches since the last barrier.
    let mut credits: Vec<(u64, u64)> = Vec::new();
    let mut inside: Vec<Batch> = Vec::new();
    let mut open_credit: Option<(u32, u64)> = None;
    let mut open_wait: Option<(u32, u64)> = None;
    let mut batches: Vec<Batch> = Vec::new();
    let mut drops = 0u32;
    // NC's records since the last barrier, `(tag, time)`, and those its log lost.
    let mut nc: Vec<(u32, u64)> = Vec::new();
    let mut nc_lost = 0u64;
    // NC's counter samples since the last barrier, `(kind, time, values)`, the one being read and
    // the values it still lacks, and B's stamps of each pair's start and of its writer wait's end.
    let mut samples: Vec<(u32, u64, Vec<u32>)> = Vec::new();
    let mut sample_left = 0usize;
    let (mut starts, mut writer_ends) = (Vec::new(), Vec::new());
    // A table being read: its batches, why it cannot be used (if it cannot), and its times so far.
    let mut table: Option<(usize, Option<usize>, Vec<u64>)> = None;
    // The run totals after a table's times: the index in `batches` of its pair's last batch, if
    // the pair was told, and the totals so far.
    let mut totals: Option<(Option<usize>, Vec<u64>)> = None;
    let mut pairs = Vec::new();
    let mut open = None;
    let mut deferred: Option<u64> = None;
    for &(event, t) in &stamps[start..] {
        match event {
            Event::Entry {
                begin: true,
                op: op::LAUNCH,
                ..
            } => {
                credits.clear();
                inside.clear();
            }
            Event::Entry {
                begin: true,
                op: op::CB,
                arg,
            } => open_credit = Some((arg, t)),
            Event::Entry {
                begin: false,
                op: op::CB,
                ..
            } => {
                let Some((arg, b)) = open_credit.take() else {
                    continue;
                };
                let action = Action::decode(arg & 3);
                match Stream::decode(arg >> 2) {
                    Some(Stream::Input) => {
                        credits.push((b, t));
                        if action == Some(Action::Reserve) {
                            inside.push(Batch::default());
                        }
                    }
                    // Inside an input batch (its reserve stamped, its push not yet).
                    Some(Stream::Transfer) if credits.len() % 2 == 1 => {
                        if let Some(x) = inside.last_mut() {
                            match action {
                                Some(Action::Reserve) => x.transfer[..2].copy_from_slice(&[b, t]),
                                Some(Action::Push) => x.transfer[2..].copy_from_slice(&[b, t]),
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::Entry {
                begin: true,
                op: o @ (op::WAIT_CREDIT | op::CREDIT),
                ..
            } => open_wait = Some((o, t)),
            Event::Entry {
                begin: false,
                op: op::WAIT_CREDIT | op::CREDIT,
                ..
            } => {
                let Some((o, b)) = open_wait.take() else {
                    continue;
                };
                if credits.len() % 2 == 1 {
                    if let Some(x) = inside.last_mut() {
                        let d = t.saturating_sub(b);
                        if o == op::WAIT_CREDIT {
                            x.credit_wait += d;
                        } else {
                            x.credit += d;
                        }
                    }
                }
            }
            Event::Entry { begin, op, arg }
                if !begin && op | arg << 8 == tt_isa::dm::trace_mode::WRITER_WAIT =>
            {
                writer_ends.push(t)
            }
            Event::Entry { begin, op, arg }
                if begin && op | arg << 8 == tt_isa::dm::trace_mode::PAIR_START =>
            {
                starts.push(t)
            }
            Event::NcRecord { tag } if tt_isa::dm::nc_counters::sample(tag).is_some() => {
                let n = tt_isa::dm::nc_counters::sample(tag).unwrap_or(0) as usize;
                samples.push((tt_isa::dm::nc_log::kind(tag), t, Vec::with_capacity(n)));
                sample_left = 2 * n;
            }
            Event::NcValue { high, bits } if sample_left > 0 => {
                sample_left -= 1;
                if let Some((_, _, v)) = samples.last_mut() {
                    if high {
                        if let Some(x) = v.last_mut() {
                            *x |= bits << 16;
                        }
                    } else {
                        v.push(bits);
                    }
                }
            }
            Event::NcRecord { tag } => nc.push((tag, t)),
            Event::NcLost { records } => nc_lost += u64::from(records),
            Event::BatchBase { .. } => {
                // Not replaced by its record: not in the log.
                out.dropped[4] += 1;
                drops += 1;
            }
            Event::BatchRepeat => out.repeats += 1,
            Event::BatchTotal { amount } => {
                let Some((_, v)) = totals.as_mut() else {
                    continue;
                };
                v.push(amount);
                if v.len() == 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS as usize {
                    let (at, v) = totals.take().expect("just matched");
                    if let Some(b) = at.and_then(|i| batches.get_mut(i)) {
                        b.roles = RoleTotals::from_words(&v);
                    }
                }
            }
            Event::BatchTable {
                batches: n,
                truncated,
                mismatched,
            } => {
                totals = None;
                if table.take().is_some() {
                    out.dropped[5] += 1;
                    drops += 1;
                }
                let want = 2 * n as usize;
                if n == 0 {
                    // No times follow: one role logged none (its count was zero).
                    out.dropped[3] += 1;
                    drops += 1;
                    credits.clear();
                    inside.clear();
                    continue;
                }
                let why = if truncated {
                    Some(2)
                } else if mismatched {
                    Some(3)
                } else if credits.len() < want {
                    Some(0)
                } else if credits.len() > want {
                    Some(1)
                } else {
                    None
                };
                table = Some((n as usize, why, Vec::new()));
            }
            Event::BatchTime => {
                let Some((n, _, times)) = table.as_mut() else {
                    continue;
                };
                times.push(t);
                if times.len() == 2 * words * *n {
                    let (n, why, times) = table.take().expect("just matched");
                    let mut pair = Vec::with_capacity(n);
                    if why.is_none() {
                        for i in 0..n {
                            let (r, p) = (credits[2 * i], credits[2 * i + 1]);
                            let at = |k: usize| times[2 * words * i + k];
                            pair.push(Batch {
                                reserve: r.0,
                                granted: r.1,
                                issued: p.0,
                                landed: p.1,
                                t0: [at(0), at(1), at(2)],
                                t2: [at(3), at(4), at(5)],
                                ..inside.get(i).copied().unwrap_or_default()
                            });
                        }
                    }
                    let why = why.or_else(|| (!in_protocol_order(&pair)).then_some(6));
                    if let Some(why) = why {
                        out.dropped[why] += 1;
                        drops += 1;
                        totals = Some((None, Vec::new()));
                    } else {
                        out.told += 1;
                        batches.extend(pair);
                        totals = Some((batches.len().checked_sub(1), Vec::new()));
                    }
                    credits.clear();
                    inside.clear();
                }
            }
            Event::Entry {
                begin: true,
                op: op::BARRIER,
                ..
            } => {
                totals = None;
                let mut logged =
                    NcStats::of(&std::mem::take(&mut nc), std::mem::take(&mut nc_lost));
                logged.counters = NcCounts::of(
                    &std::mem::take(&mut samples),
                    &std::mem::take(&mut starts),
                    &std::mem::take(&mut writer_ends),
                );
                open = Some((
                    t,
                    std::mem::take(&mut batches),
                    std::mem::take(&mut drops),
                    logged,
                ))
            }
            Event::Entry {
                begin: false,
                op: op::BARRIER,
                ..
            } => {
                let (arrive, b, d, logged) = open.take()?;
                pairs.push((arrive, t, b, d, logged));
            }
            Event::Entry { begin, op, arg }
                if open.is_none() && op | arg << 8 == tt_isa::dm::SPLIT_WAIT =>
            {
                // A split barrier's deferred wait is the barrier's, not the next op's work.
                match (begin, deferred.take()) {
                    (true, _) => deferred = Some(t),
                    (false, Some(t0)) => {
                        if let Some((_, release, ..)) = pairs.last_mut() {
                            *release += t.saturating_sub(t0);
                        }
                    }
                    (false, None) => {}
                }
            }
            _ => {}
        }
    }
    let mut pairs = pairs.into_iter();
    let mut since = (lo == 0).then_some(stamps[start].1);
    let mut count = 0u32;
    for b in seq {
        if hi == 0 || (lo <= count && count < hi) {
            let (arrive, release, batches, drops, logged) = pairs.next()?;
            if let (Some(k), Some(s)) = (b.arrival_of, since) {
                if !batches.is_empty()
                    || logged.records > 0
                    || logged.counters != NcCounts::default()
                {
                    out.ops.push((k as usize, s, arrive, batches, logged));
                }
                if drops > 0 {
                    out.dropped_ops.push((k as usize, drops));
                }
            }
            since = Some(release);
        } else {
            since = None;
        }
        count += b.counts;
    }
    pairs.next().is_none().then_some(out)
}
