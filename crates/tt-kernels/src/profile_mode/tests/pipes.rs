//! A streamed pair's batches, NC's records and the logs spliced into the stamps.

use super::*;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

use crate::profile::Event;

/// One op on a unit: a pair of two batches through a one-batch ring, its credits stamped as
/// `CB` entries, and after its kernel the roles' tables as the host splices them from the log
/// (`BATCH_TABLE` with `header`, a `BATCH_TIME` a clock read); then the unit's arrival at 430.
/// A `CB` entry's two stamps, its stream and action in the detail (`dm::entry_detail`).
fn cb(
    stream: tt_isa::dataflow::Stream,
    action: tt_isa::dataflow::Action,
    t0: u64,
    t1: u64,
) -> [TraceEvent; 2] {
    let w = [op::CB, stream.word(), action.word(), 2, 0, 0, 0, 0];
    let d = tt_isa::dm::entry_detail(&w);
    [e(ev::ENTRY_BEGIN, d, t0), e(ev::ENTRY_END, d, t1)]
}

/// A credit entry's two stamps (`WAIT_CREDIT` or `CREDIT`) on credit word `word`.
fn credit_entry(o: u32, word: u32, t0: u64, t1: u64) -> [TraceEvent; 2] {
    let at = tt_isa::dm::credit_word(word);
    let w = if o == op::WAIT_CREDIT {
        [o, at, 1, 0, 0, 0, 0, 0]
    } else {
        [o, 1, 2, at, 1, 0, 0, 0]
    };
    let d = tt_isa::dm::entry_detail(&w);
    [e(ev::ENTRY_BEGIN, d, t0), e(ev::ENTRY_END, d, t1)]
}

fn pair_of_two(header: u32, times: &[u64]) -> Vec<TraceEvent> {
    use tt_isa::dataflow::{Action::*, Stream::*};
    let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
    v.extend(entry(op::LAUNCH, 101, 103));
    v.extend(cb(Input, Reserve, 104, 108));
    v.extend(cb(Input, Push, 140, 170));
    v.extend(cb(Input, Reserve, 172, 224));
    v.extend(cb(Input, Push, 260, 290));
    v.push(e(ev::ENTRY_BEGIN, op::KERNEL_WAIT, 291));
    v.push(e(ev::ROLES_DONE, 7, 410));
    v.push(e(ev::BATCH_TABLE, header, 416));
    v.extend(times.iter().map(|&t| e(ev::BATCH_TIME, 0, t)));
    v.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
    v.extend(entry(op::BARRIER, 430, 440));
    v.push(e(ev::LIST_END, 1, 441));
    v
}

/// A multicast sender's pair (`tile_op::multicast`): each batch's input reserve, its transfer
/// reserve and push around the gather, a credit (a wait for `B`'s strip, or a free), its input
/// push; NC's log between the kernel and the barrier. `args` false stamps every `CB` with its
/// op alone, as the meter's stamps were before they named their stream.
fn sender_pair(args: bool, transfer_push: bool) -> Vec<TraceEvent> {
    use tt_isa::dataflow::{Action::*, Stream::*};
    let cb = |s, a, t0, t1| {
        if args {
            cb(s, a, t0, t1)
        } else {
            entry(op::CB, t0, t1)
        }
    };
    let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
    v.extend(entry(op::LAUNCH, 101, 103));
    v.extend(cb(Input, Reserve, 104, 108));
    v.extend(cb(Transfer, Reserve, 110, 112));
    if transfer_push {
        v.extend(cb(Transfer, Push, 130, 135));
    }
    v.extend(credit_entry(op::WAIT_CREDIT, 3, 136, 138));
    v.extend(cb(Input, Push, 140, 170));
    v.extend(cb(Input, Reserve, 172, 224));
    v.extend(cb(Transfer, Reserve, 226, 228));
    v.extend(credit_entry(op::CREDIT, 4, 229, 230));
    v.extend(cb(Transfer, Push, 250, 255));
    v.extend(cb(Input, Push, 260, 290));
    v.push(e(ev::ENTRY_BEGIN, op::KERNEL_WAIT, 291));
    v.push(e(ev::ROLES_DONE, 7, 410));
    v.push(e(ev::BATCH_TABLE, 2, 416));
    v.extend(ROLE_TIMES.iter().map(|&t| e(ev::BATCH_TIME, 0, t)));
    v.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
    v.extend(entry(op::BARRIER, 430, 440));
    v.push(e(ev::LIST_END, 1, 441));
    // Each NC record before the first stamp later than it, as `splice_nc_log` merges them (a
    // batch table's back-dated times stay after their table).
    let mut nc: Vec<TraceEvent> = NC_RECORDS
        .iter()
        .map(|&(tag, t)| e(ev::NC_RECORD, tag, t))
        .collect();
    nc.push(e(ev::NC_LOST, 2, 424));
    let mut out = Vec::new();
    let mut nc = nc.into_iter().peekable();
    for x in v {
        while let Some(r) = nc.next_if(|r| r.cycles < x.cycles) {
            out.push(r);
        }
        out.push(x);
    }
    out
}

/// A sender NC's log over one strip and its output: `(tag, time)`.
const NC_RECORDS: [(u32, u64); 12] = {
    use tt_isa::dm::nc_log::*;
    const T: u32 = 2 << 2;
    const O: u32 = 1 << 2;
    [
        (tag(ANCHOR, 0), 200),
        (tag(CB, T | 1), 202),
        (tag(WAIT_CREDIT, 1), 236),
        (tag(MCAST, 0), 240),
        (tag(SETTLE, 0), 262),
        (tag(CREDIT, 0), 270),
        (tag(MCAST, 1), 276),
        (tag(CB, T | 3), 280),
        (tag(CB, O | 1), 284),
        (tag(WRITE, 0), 390),
        (tag(CB, O | 3), 420),
        (tag(END, 0), 424),
    ]
};

/// NC's records split its time by the entry each began, until the next: a strip's transfer
/// wait, its readers' frees, the multicast and its acknowledgements, the ready word, the pop;
/// then its own output's wait, write and pop.
#[test]
fn nc_records_split_its_time_by_what_it_waited_for() {
    let s = NcStats::of(&NC_RECORDS, 2);
    assert_eq!(
        s,
        NcStats {
            records: 12,
            lost: 2,
            strips: 1,
            outputs: 1,
            transfer_wait: 34,
            transfer_pop: 4,
            output_wait: 106,
            output_pop: 4,
            credit_wait: 4,
            credit: 6,
            multicast: 22,
            settle: 8,
            copy: 4,
            write: 30,
            other: 2,
            idle: 0,
            counters: NcCounts::default(),
        }
    );
    assert_eq!(s.busy(), 424 - 200);
    // A gap from a list's end to the next list's anchor is idle, not NC's work.
    let mut two = NC_RECORDS.to_vec();
    two.push((tt_isa::dm::nc_log::tag(tt_isa::dm::nc_log::ANCHOR, 0), 500));
    let t = NcStats::of(&two, 0);
    assert_eq!((t.idle, t.busy(), t.records), (76, 224, 13));
}

/// A sender's B stamps a transfer reserve and push inside each input batch, and credits: told
/// apart by the stream the stamp names, the pair joins its tables as a reader's does, each
/// batch carrying its transfer's times and credits, and its NC's log rides with the op. With
/// every `CB` stamped as its op alone (the meter before), the pair has twice the credits its
/// tables want and is dropped; and a batch whose transfer push was not stamped breaks the
/// protocol's order and is dropped as such.
#[test]
fn a_senders_transfers_join_beside_its_input_credits() {
    let seq = [UnitBarrier {
        arrival_of: Some(0),
        counts: 1,
    }];
    let found = unit_pipes(&sender_pair(true, true), &seq, 0, 0).unwrap();
    assert_eq!(found.dropped, [0; DROP_REASONS.len()]);
    assert_eq!(found.told, 1);
    let (k, since, arrive, batches, nc) = &found.ops[0];
    assert_eq!((*k, *since, *arrive), (0, 100, 430));
    assert_eq!(*nc, NcStats::of(&NC_RECORDS, 2));
    assert_eq!(batches[0].transfer, [110, 112, 130, 135]);
    assert_eq!((batches[0].credit_wait, batches[0].credit), (2, 0));
    assert_eq!(batches[1].transfer, [226, 228, 250, 255]);
    assert_eq!((batches[1].credit_wait, batches[1].credit), (0, 1));
    assert_eq!(
        (batches[1].reserve, batches[1].landed),
        (172, 290),
        "the transfer credits are not the input's"
    );
    let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
    assert!(p.sender());
    assert_eq!(
        (p.sent, p.transfer_ring, p.gather, p.transfer_land),
        (2, 2 + 2, 18 + 22, 5 + 5)
    );
    assert_eq!((p.credit_wait, p.credit), (2, 1));

    let dropped = |v: Vec<TraceEvent>| {
        let found = unit_pipes(&v, &seq, 0, 0).unwrap();
        DROP_REASONS
            .iter()
            .zip(found.dropped)
            .find(|(_, n)| *n > 0)
            .map(|(why, _)| *why)
    };
    assert_eq!(dropped(sender_pair(false, true)), Some("more credits"));
    assert_eq!(dropped(sender_pair(true, false)), Some("disordered"));
}

/// NC's log, merged into a unit's stamps: an anchor's word placed as the full counter nearest
/// before the read, across a 2^32 boundary too; each record from the one before, across its
/// field's wrap; records before any anchor left out; and what was lost after the last.
#[test]
fn the_nc_log_is_placed_on_the_counter_and_merged_by_time() {
    use tt_isa::dm::nc_log::*;
    let ev_at = |cycles: u64| e(ev::LIST_BEGIN, 1, cycles);
    let low = 0x03FF_FFF0u32;
    let log = vec![
        // Before any anchor: left out.
        record(tag(OTHER, 0), 5),
        record(tag(ANCHOR, 0), low),
        low,
        record(tag(CB, 9), low.wrapping_add(0x20)),
        record(tag(END, 0), low.wrapping_add(0x41)),
    ];
    let now = (1u64 << 32) + 0x0400_1000;
    let base = (1u64 << 32) + u64::from(low);
    let events = vec![ev_at(base - 1), ev_at(base + 0x30), ev_at(now)];
    let out = splice_nc_log(events, &log, 3, now);
    let got: Vec<(u32, u64)> = out
        .iter()
        .map(|x| (ev::split(x.token).1, x.cycles))
        .collect();
    assert_eq!(
        got,
        vec![
            (ev::LIST_BEGIN, base - 1),
            (ev::NC_RECORD, base),
            (ev::NC_RECORD, base + 0x20),
            (ev::LIST_BEGIN, base + 0x30),
            // 0x41 past the anchor, to within the bits a record drops.
            (ev::NC_RECORD, base + 0x40),
            (ev::NC_LOST, base + 0x40),
            (ev::LIST_BEGIN, now),
        ]
    );
    assert_eq!(
        Event::decode(out[2].token),
        Event::NcRecord { tag: tag(CB, 9) }
    );
    assert_eq!(Event::decode(out[5].token), Event::NcLost { records: 3 });
    // An anchor whose low word is past the counter's now is from before its last wrap.
    let late = splice_nc_log(
        Vec::new(),
        &[record(tag(ANCHOR, 0), 0xFFFF_FF00), 0xFFFF_FF00],
        0,
        (2 << 32) + 0x100,
    );
    assert_eq!(late[0].cycles, (1 << 32) + 0xFFFF_FF00);
    // An empty log leaves the stamps as they were.
    assert_eq!(splice_nc_log(vec![ev_at(7)], &[], 0, 9), vec![ev_at(7)]);
}

/// NC's counter samples (`tt_isa::dm::nc_counters`) are placed by their own clock word, carry
/// their values as halves in order, and leave the entry records' times as they were; per op,
/// each pair's two samples give the counts' differences (across a wrap too), its time, and how
/// far each stood from B's stamps of the same pair.
#[test]
fn a_counter_sample_rides_the_stream_and_pairs_by_op() {
    use tt_isa::dm::nc_counters::{BEGIN, END_KIND, VALUE_EVENT};
    use tt_isa::dm::nc_log::*;
    let low = 0x1000u32;
    let log = vec![
        record(tag(BEGIN, 2), low),
        low,
        0xFFFF_FFF0,
        0x0001_2345,
        record(tag(ANCHOR, 0), low + 8),
        low + 8,
        record(tag(WRITE, 0), low + 0x20),
        record(tag(END, 0), low + 0x60),
        record(tag(END_KIND, 2), low + 0x64),
        low + 0x64,
        0x0000_0010,
        0x0001_2345 + 700,
    ];
    let now = (5u64 << 32) + 0x10_0000;
    let base = (5u64 << 32) + u64::from(low);
    let out = splice_nc_log(Vec::new(), &log, 0, now);
    let got: Vec<(Event, u64)> = out
        .iter()
        .map(|x| (Event::decode(x.token), x.cycles))
        .collect();
    let half = |high, bits| Event::NcValue { high, bits };
    assert_eq!(
        got,
        vec![
            (Event::NcRecord { tag: tag(BEGIN, 2) }, base),
            (half(false, 0xFFF0), base),
            (half(true, 0xFFFF), base),
            (half(false, 0x2345), base),
            (half(true, 0x0001), base),
            (
                Event::NcRecord {
                    tag: tag(ANCHOR, 0)
                },
                base + 8
            ),
            (Event::NcRecord { tag: tag(WRITE, 0) }, base + 0x20),
            (Event::NcRecord { tag: tag(END, 0) }, base + 0x60),
            (
                Event::NcRecord {
                    tag: tag(END_KIND, 2)
                },
                base + 0x64
            ),
            (half(false, 0x0010), base + 0x64),
            (half(true, 0), base + 0x64),
            (half(false, (0x2345 + 700) & 0xFFFF), base + 0x64),
            (half(true, (0x0001_2345 + 700) >> 16), base + 0x64),
        ]
    );
    assert_eq!(ev::split(out[1].token).1, VALUE_EVENT);
    // A sample cut short by the log's end is left out, with what follows.
    assert!(splice_nc_log(Vec::new(), &log[..3], 0, now).is_empty());

    let samples = vec![
        (BEGIN, 1000, vec![0xFFFF_FFF0, 50]),
        (END_KIND, 1600, vec![0x10, 750]),
        (BEGIN, 2000, vec![7, 7]),
        (END_KIND, 2100, vec![9, 17]),
        // Its pair's end was lost.
        (BEGIN, 3000, vec![0, 0]),
    ];
    let c = NcCounts::of(&samples, &[900, 1950], &[1640, 2110]);
    assert_eq!((c.pairs, c.unpaired, c.cycles), (2, 1, 600 + 100));
    assert_eq!(&c.deltas[..2], &[0x20 + 2, 700 + 10]);
    assert_eq!((c.begin_after, c.end_before), (Some(100), Some(40)));
    // Added over units, the greatest distances are kept.
    let mut sum = c;
    sum.add(&NcCounts {
        begin_after: Some(5),
        end_before: Some(90),
        ..c
    });
    assert_eq!(
        (sum.pairs, sum.begin_after, sum.end_before),
        (4, Some(100), Some(90))
    );
    assert_eq!(c.misses, 0);
    // The most a pair lost to NC's late start: the second's 50 of its 150 cycles.
    assert_eq!(c.lost_ppm, 50 * 1_000_000 / 150);
    // A first sample further than the miss line after B's start marks its pair; B seeing NC's
    // end late is B's poll, told as `end_before`, not a miss. The same pairs, later.
    let late: Vec<_> = samples[..4]
        .iter()
        .map(|(k, t, v)| (*k, t + 5000, v.clone()))
        .collect();
    let far = NcCounts::of(
        &late,
        &[6000 - COUNTER_MISS_CYCLES - 1, 6950],
        &[6640, 7100 + COUNTER_MISS_CYCLES],
    );
    assert_eq!((far.pairs, far.misses), (2, 1));
    let both = NcCounts::of(
        &late,
        &[6000 - COUNTER_MISS_CYCLES - 1, 6950],
        &[6640, 7100 + COUNTER_MISS_CYCLES + 1],
    );
    assert_eq!(
        (both.misses, both.end_before),
        (1, Some(COUNTER_MISS_CYCLES + 1))
    );
}

const ROLE_TIMES: [u64; 12] = [128, 192, 224, 128, 160, 256, 256, 320, 352, 256, 288, 384];

/// A pair's credits (reserve, then push, per batch) join the roles' tables in order, each
/// table time counted back from its base; the op's stats follow from the batches.
#[test]
fn a_pairs_credits_join_the_roles_batch_tables() {
    let seq = [UnitBarrier {
        arrival_of: Some(0),
        counts: 1,
    }];
    let found = unit_pipes(&pair_of_two(2, &ROLE_TIMES), &seq, 0, 0).unwrap();
    assert_eq!(found.dropped, [0; DROP_REASONS.len()]);
    assert_eq!((found.told, found.repeats), (1, 0));
    let batches = vec![
        Batch {
            reserve: 104,
            granted: 108,
            issued: 140,
            landed: 170,
            t0: [128, 192, 224],
            t2: [128, 160, 256],
            ..Batch::default()
        },
        Batch {
            reserve: 172,
            granted: 224,
            issued: 260,
            landed: 290,
            t0: [256, 320, 352],
            t2: [256, 288, 384],
            ..Batch::default()
        },
    ];
    assert_eq!(
        found.ops,
        vec![(0, 100, 430, batches.clone(), NcStats::default())]
    );
    // The credit protocol's own order holds in them: a batch lands before T0 sees it, and with
    // a ring of one batch, the next batch's grant comes after T0's pop of this one.
    assert!(batches.iter().all(|b| b.landed <= b.t0[1]));
    assert!(batches[1].granted >= batches[0].t0[2]);
    assert_eq!(
        PipeStats::of(100, 430, &batches),
        PipeStats {
            batches: 2,
            work: 330,
            head: 4,
            ring: 4 + 52,
            issue: 32 + 36,
            land: 30 + 30,
            starve: 64 + 64,
            kernel: 64 + 64,
            out_wait: 32 + 32,
            tail: 430 - 384,
            // Batch 1's reads, 224..290, beside batch 0's kernel, 192..256.
            overlap: 32,
            pipe: 384 - 108,
            // 62 for batch 0's reads, then max(66, 64), then batch 1's kernel.
            ideal: 62 + 66 + 64,
            // Each batch packed 32 after T0 popped it (224 -> 256, 352 -> 384).
            packing_tail: 32 + 32,
            ..PipeStats::default()
        }
    );
}

/// A record's role totals (`mailbox::ROLE_TOTAL_WORDS` a role, after the times) come out as
/// `BATCH_TOTAL`s at the base's time, rounded to the unit; `unit_pipes` puts them on the told
/// pair's last batch, and the op's stats sum them. A record without them (the log ended) adds
/// none, and totals after a dropped table, or short of a role's, go nowhere.
#[test]
fn a_runs_role_totals_ride_with_its_last_batch() {
    // In units of 64, five a role (push, drain, words, wait, retire): T0, T1 (no words
    // counted: fused code), T2.
    let units: [u32; 15] = [5, 2, 1, 1, 3, 12, 1, 0, 0, 3, 2, 1, 1, 6, 3];
    let mut log = vec![1u32, 50, 80, 90, 60, 95, 99];
    log.extend(units.iter().map(|&u| (u << 6).saturating_sub(31))); // rounds back to `u`
    let base = 1000u64;
    let out = splice_batch_log(vec![e(ev::BATCH_BASE, 0, base)], &log);
    let totals: Vec<TraceEvent> = units.iter().map(|&u| e(ev::BATCH_TOTAL, u, base)).collect();
    assert_eq!(out[7..], totals[..]);
    assert_eq!(
        Event::decode(out[7].token),
        Event::BatchTotal { amount: 5 << 6 }
    );
    // A record without them adds none.
    assert_eq!(
        splice_batch_log(vec![e(ev::BATCH_BASE, 0, base)], &log[..7]).len(),
        7
    );

    let seq = [UnitBarrier {
        arrival_of: Some(0),
        counts: 1,
    }];
    let with = |units: &[u32], times: &[u64]| {
        let mut v = pair_of_two(2, times);
        let at = v
            .iter()
            .rposition(|x| ev::split(x.token).1 == ev::BATCH_TIME)
            .unwrap();
        for (i, &u) in units.iter().enumerate() {
            v.insert(at + 1 + i, e(ev::BATCH_TOTAL, u, 416));
        }
        unit_pipes(&v, &seq, 0, 0).unwrap()
    };
    let found = with(&units, &ROLE_TIMES);
    let batches = &found.ops[0].3;
    let want = RoleTotals::from_words(&units.map(|u| u64::from(u) << 6));
    assert_eq!(batches[0].roles, RoleTotals::default());
    assert_eq!(batches[1].roles, want);
    assert_eq!(want.push, [5 << 6, 12 << 6, 2 << 6]);
    assert_eq!(want.retire, [3 << 6, 3 << 6, 3 << 6]);
    let p = PipeStats::of(100, 430, batches);
    assert_eq!(p.roles, want);
    assert_eq!(p.roles.cycles_a_word(0), Some(5.0));
    assert_eq!(p.roles.cycles_a_word(1), None, "T1 counted no words");
    assert_eq!(p.roles.cycles_a_word(2), Some(2.0));
    // Short of a role's: nothing attached.
    let short = with(&units[..14], &ROLE_TIMES);
    assert!(short.ops[0].3.iter().all(|b| !b.roles.any()));
    // After a table that is dropped (its times out of the protocol's order): nowhere.
    let mut bad = ROLE_TIMES;
    bad.swap(1, 2);
    let dropped = with(&units, &bad);
    assert!(dropped.ops.is_empty() && dropped.told == 0);
}

/// The host puts each logged table in place of its base: the header as a `BATCH_TABLE`, each
/// clock read on the full counter, counting back from the base's (across a wrap of the low
/// word too); a base without a record, or with the log full, stays.
#[test]
fn a_logged_table_takes_its_bases_place() {
    let base = (7u64 << 32) + 100;
    let log = [
        0xdead,
        1 | ev::BATCH_MISMATCHED,
        50,
        80,
        90,
        u32::MAX - 9, // 110 cycles before the base, across the low word's wrap
        60,
        95,
    ];
    let stream = vec![
        e(ev::KICK, 1, base - 500),
        e(ev::BATCH_BASE, 1, base),
        e(ev::BATCH_BASE, 1, base + 2), // the timestamper's repeat
        e(ev::BATCH_BASE, ev::BATCH_LOG_FULL, base + 10),
        e(ev::BATCH_BASE, 40, base + 20),
    ];
    let out = splice_batch_log(stream.clone(), &log);
    let at = |t: u64| e(ev::BATCH_TIME, 0, t);
    assert_eq!(
        out,
        vec![
            stream[0],
            e(ev::BATCH_TABLE, 1 | ev::BATCH_MISMATCHED, base),
            at((7 << 32) + 50),
            at((7 << 32) + 80),
            at((7 << 32) + 90),
            at(base - 110),
            at((7 << 32) + 60),
            at((7 << 32) + 95),
            e(ev::BATCH_REPEAT, 0, base + 2),
            stream[3],
            stream[4],
        ]
    );
}

/// A table that cannot be joined is dropped and counted, not misattributed: its count against
/// the pair's credits, a time past what a detail can say, the roles' counts differing, or more
/// batches than the table held.
#[test]
fn a_batch_table_that_does_not_join_is_dropped() {
    let seq = [UnitBarrier {
        arrival_of: Some(0),
        counts: 1,
    }];
    let dropped = |v: Vec<TraceEvent>| {
        let found = unit_pipes(&v, &seq, 0, 0).unwrap();
        assert!(found.ops.is_empty());
        assert_eq!(
            found.dropped_ops.iter().map(|d| d.1).sum::<u32>(),
            1,
            "op 0's"
        );
        found
            .dropped
            .iter()
            .position(|&n| n == 1)
            .filter(|_| found.dropped.iter().sum::<u32>() == 1)
            .map(|why| DROP_REASONS[why])
    };
    assert_eq!(
        dropped(pair_of_two(1, &ROLE_TIMES[..6])),
        Some("more credits"),
        "one batch for two"
    );
    // A base the host found no record for stays in the stream.
    let mut unlogged = pair_of_two(2, &ROLE_TIMES);
    let at = unlogged
        .iter()
        .position(|x| ev::split(x.token).1 == ev::BATCH_TABLE)
        .unwrap();
    unlogged.truncate(at);
    unlogged.push(e(ev::BATCH_BASE, ev::BATCH_LOG_FULL, 416));
    unlogged.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
    unlogged.extend(entry(op::BARRIER, 430, 440));
    assert_eq!(dropped(unlogged), Some("not in the log"));
    assert_eq!(
        dropped(pair_of_two(2 | ev::BATCH_MISMATCHED, &ROLE_TIMES)),
        Some("mismatched")
    );
    assert_eq!(
        dropped(pair_of_two(2 | ev::BATCH_TRUNCATED, &ROLE_TIMES)),
        Some("truncated")
    );
    // A join out of the protocol's order: T2 pushing batch 0 (at 40) before T0 saw it (192),
    // further apart than the stamps' resolution (`CROSS_CORE_SLACK`).
    let mut early = ROLE_TIMES;
    early[3..6].copy_from_slice(&[16, 32, 40]);
    const { assert!(40 + CROSS_CORE_SLACK < 192) };
    assert_eq!(dropped(pair_of_two(2, &early)), Some("disordered"));
    // Three batches' tables against the pair's two batches of credits.
    let three: Vec<u64> = ROLE_TIMES.iter().chain(&ROLE_TIMES[..6]).copied().collect();
    assert_eq!(dropped(pair_of_two(3, &three)), Some("fewer credits"));
    // And barriers that do not line up with the stream refuse the replay.
    let two = [seq[0], seq[0]];
    assert_eq!(unit_pipes(&pair_of_two(2, &ROLE_TIMES), &two, 0, 0), None);
}

/// The pipeline detail stamps as `Ops` does, one base more after each kernel's wait, and B's
/// credits.
#[test]
fn the_pipeline_detail_adds_a_base_to_each_wait() {
    let (ops, pipeline) = (
        ProfileOptions::default(),
        ProfileOptions {
            detail: Detail::Pipeline,
            ..ProfileOptions::default()
        },
    );
    assert_eq!(
        pipeline.trace_mode() & tt_isa::dm::trace_mode::MODE,
        tt_isa::dm::trace_mode::OPS
    );
    for o in [op::KERNEL, op::KERNEL_WAIT] {
        assert_eq!(pipeline.stamps(o), ops.stamps(o) + 1);
    }
    for o in [op::BARRIER, op::CB, op::LAUNCH, op::READ] {
        assert_eq!(pipeline.stamps(o), ops.stamps(o));
    }
    // And B's credits, which `Ops` does not stamp.
    for o in [op::WAIT_CREDIT, op::CREDIT] {
        assert_eq!((ops.stamps(o), pipeline.stamps(o)), (0, 3));
    }
    let m = tt_isa::dm::trace_mode::CREDITS | tt_isa::dm::trace_mode::NC_LOG;
    assert_eq!(pipeline.trace_mode() & m, m);
    assert_eq!(ops.trace_mode() & m, 0);
}

#[test]
fn the_math_roles_totals_go_to_the_op_whose_kernel_they_follow() {
    // A kernel's three totals, in units of 64.
    let totals = |push: u32, drain: u32, words: u32| {
        [
            (ev::ROLE_PUSH, push),
            (ev::ROLE_DRAIN, drain),
            (ev::ROLE_WORDS, words),
        ]
        .map(|(event, units)| TraceEvent {
            token: ev::token_with(ev::MOVER, event, units),
            cycles: 0,
        })
    };
    let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
    v.extend(entry(op::KERNEL_WAIT, 110, 140));
    v.extend(totals(3, 1, 1));
    v.extend(entry(op::BARRIER, 150, 160)); // arrives at 0
    v.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
    v.extend(entry(op::KERNEL_WAIT, 210, 240));
    v.extend(totals(5, 0, 2));
    v.extend(entry(op::KERNEL_WAIT, 245, 250));
    v.extend(totals(2, 2, 1));
    v.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
    v.extend(entry(op::BARRIER, 400, 401)); // waits for 4
    let got = unit_times(&v, &sat_out(), 5, 0, 0).unwrap();
    let sums: Vec<_> = got
        .iter()
        .map(|(k, t)| (*k, t.push, t.drain, t.words))
        .collect();
    assert_eq!(sums, vec![(0, 3 * 64, 64, 64), (3, 7 * 64, 2 * 64, 3 * 64)]);
    // Unit 0's own op times carry them too.
    let ops = attribute_replay(&v, 0, Detail::Ops);
    assert_eq!((ops[0].push, ops[0].drain, ops[0].words), (3 * 64, 64, 64));
    // A wait now stamps three more events when the totals are on.
    let on = ProfileOptions::default();
    let off = ProfileOptions { push: false, ..on };
    assert_eq!(
        (on.stamps(op::KERNEL_WAIT), off.stamps(op::KERNEL_WAIT)),
        (6, 3)
    );
    assert_eq!(on.stamps(op::LAUNCH), 3);
}
