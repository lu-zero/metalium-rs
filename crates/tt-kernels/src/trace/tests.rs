//! Captures, their encoding and their loops.

use super::*;

use tt_isa::dm;
use tt_isa::dm::{op, record};

/// A capture whose op failed on the card says so, not only that it is stale.
#[test]
fn a_failure_is_told_before_the_stale_epoch_it_led_to() {
    use crate::tensor::TensorError;
    use CaptureFailure::{Crowded, Other, Scattered};
    let why = |s: &str| Some(s.to_string());
    assert!(refusal(false, None, None).is_none());
    // A failure from before the capture is not its own.
    assert!(refusal(false, why("list 3 timed out"), None).is_none());
    let trace = |e: Option<TensorError>| match e {
        Some(TensorError::Trace(e)) => e,
        e => panic!("{e:?}"),
    };
    assert_eq!(trace(refusal(true, None, None)), TraceError::Stale);
    for (lost, failed) in [
        (why("list 3 timed out"), None),
        (None, why("list 3 timed out")),
        (why("list 3 timed out"), why("matmul: list 3 timed out")),
        (why("list 3 timed out"), why("matmul: gave up")),
    ] {
        // Its programs' room is not why, whatever they were refused for: taking it again would
        // not bring the traces beside it back.
        for tag in [Other as fn(String) -> CaptureFailure, Scattered, Crowded] {
            let e = trace(refusal(true, lost.clone(), failed.clone().map(tag)));
            assert!(matches!(e, TraceError::Lost(_)), "{e:?}");
            assert!(e.to_string().contains("list 3 timed out"), "{e}");
        }
    }
    let room = |tag: fn(String) -> CaptureFailure| refusal(false, None, why("no room").map(tag));
    assert!(matches!(
        trace(room(Scattered)),
        TraceError::ProgramsScattered(_)
    ));
    assert!(matches!(
        trace(room(Crowded)),
        TraceError::ProgramsCrowded(_)
    ));
    assert!(matches!(room(Other), Some(TensorError::Shape(_))));
}

/// A capture of one unit whose entries are numbered (word 1), with `PAIR_CALL`s at `calls`
/// and one op a range of `ranges`.
fn numbered(n: usize, calls: &[usize], ranges: &[std::ops::Range<usize>]) -> Capture {
    let stream = (0..n)
        .map(|i| {
            let op = if calls.contains(&i) {
                op::PAIR_CALL
            } else {
                op::WAIT
            };
            [op, i as u32, 0, 0, 0, 0, 0, 0]
        })
        .collect();
    let uc = UnitCapture {
        stream,
        pair_calls: calls.to_vec(),
        ..Default::default()
    };
    Capture {
        epoch: 0,
        serial: 0,
        barriers_base: 0,
        barriers: 0,
        barrier_ops: 0,
        units: vec![uc],
        freed: Vec::new(),
        ops: ranges
            .iter()
            .map(|r| OpRecord {
                what: "",
                label: "",
                section: "",
                sections_crossed: 0,
                entries: vec![r.clone()],
                barrier: true,
                stamps: [0; crate::profile_mode::DETAILS],
                stamps_over: [0; crate::profile_mode::DETAILS],
                bytes: Default::default(),
                unit_bytes: Vec::new(),
                ahead: Vec::new(),
                ahead_waits: Vec::new(),
                l1_top: 0,
                l1_need: 0,
                shape: 0,
                allocs: 0,
                writes_unread: Vec::new(),
                programs: Vec::new(),
                distinct: [0; 2],
                reuse: Default::default(),
                traffic: Default::default(),
                made_by: Vec::new(),
                products: Vec::new(),
                desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
                cost: Default::default(),
            })
            .collect(),
        failed: None,
        measured: Default::default(),
        weight_anchor: None,
        weight_units: 0,
        unit_anchors: Vec::new(),
        written: Vec::new(),
        region_base: None,
        applied: None,
        plan_mismatch: None,
        planned: false,
        plan_pass: false,
        plan_key: None,
        discard_if_planned: false,
        index: Default::default(),
        reuse: false,
        pooled: Vec::new(),
        pool: Default::default(),
        within: false,
    }
}

/// Each op's entries (by number) and the numbers at the `PAIR_CALL` positions.
fn contents(c: &Capture) -> (Vec<Vec<u32>>, Vec<u32>) {
    let s = &c.units[0].stream;
    let ops = c
        .ops
        .iter()
        .map(|o| s[o.entries[0].clone()].iter().map(|e| e[1]).collect())
        .collect();
    let calls = c.units[0]
        .pair_calls
        .iter()
        .map(|&p| {
            assert_eq!(
                s[p][0],
                op::PAIR_CALL,
                "a PAIR_CALL position follows its entry"
            );
            s[p][1]
        })
        .collect();
    (ops, calls)
}

#[test]
fn a_moved_block_leaves_every_op_its_own_entries() {
    // Ops 0..4, 4..10 (a PAIR_CALL at 6), 10..20 (the last holds a block 12..15 with a
    // PAIR_CALL at 13): the block moves back to 4, before the second op.
    let mut c = numbered(20, &[6, 13], &[0..4, 4..10, 10..20]);
    c.move_block(0, 12..15, 4);
    let (ops, calls) = contents(&c);
    assert_eq!(ops[0], (0..4).collect::<Vec<_>>());
    assert_eq!(ops[1], (4..10).collect::<Vec<_>>());
    assert_eq!(ops[2], [10, 11, 15, 16, 17, 18, 19]);
    assert_eq!(calls, [6, 13]);
    let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
    assert_eq!(&order[..10], [0, 1, 2, 3, 12, 13, 14, 4, 5, 6]);
    // A block at the front of the stream (the probe's background) moved after the ops.
    let mut c = numbered(12, &[5], &[3..6, 6..9, 9..12]);
    c.move_block(0, 0..3, 9);
    let (ops, calls) = contents(&c);
    assert_eq!(ops[0], [3, 4, 5]);
    assert_eq!(ops[1], [6, 7, 8]);
    assert_eq!(ops[2], [9, 10, 11]);
    assert_eq!(calls, [5]);
    let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
    assert_eq!(order, [3, 4, 5, 6, 7, 8, 0, 1, 2, 9, 10, 11]);
    // A block that starts an op's range, moved back past another op.
    let mut c = numbered(10, &[], &[0..5, 5..10]);
    c.move_block(0, 5..7, 0);
    let (ops, _) = contents(&c);
    assert_eq!(ops[0], [0, 1, 2, 3, 4]);
    assert_eq!(ops[1], [7, 8, 9]);
    let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
    assert_eq!(&order[..2], [5, 6]);
    // Back past several ops, one of them with no entries on the unit (a product it sat out,
    // `Session::set_prefetch_anchor`), a PAIR_CALL and an earlier op's list read ahead: the
    // block 16..18 of the last op moves to 3, after the first op.
    let mut c = numbered(20, &[7], &[0..3, 3..8, 8..8, 8..12, 12..20]);
    c.ops[3].ahead.push((0, 9..11));
    c.move_block(0, 16..18, 3);
    let (ops, calls) = contents(&c);
    assert_eq!(ops[0], [0, 1, 2]);
    assert_eq!(ops[1], [3, 4, 5, 6, 7]);
    assert!(ops[2].is_empty(), "the op it sat out holds nothing");
    assert_eq!(ops[3], [8, 9, 10, 11]);
    assert_eq!(ops[4], [12, 13, 14, 15, 18, 19]);
    assert_eq!(calls, [7]);
    let r = c.ops[3].ahead[0].1.clone();
    let read: Vec<u32> = c.units[0].stream[r].iter().map(|e| e[1]).collect();
    assert_eq!(read, [9, 10], "the list read ahead follows its entries");
    let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
    assert_eq!(&order[..6], [0, 1, 2, 16, 17, 3]);
}

#[test]
fn a_block_moved_before_an_arrival_is_held_by_that_op() {
    // Ops 0..5, whose last entry is the unit's arrival at its barrier, and 5..12, holding a
    // block 9..11 with a PAIR_CALL at 10: the block moves to 4, before the arrival
    // (`Session::set_read_ahead_early`), and the first op's range holds it.
    let mut c = numbered(12, &[10], &[0..5, 5..12]);
    c.units[0].stream[4][0] = op::BARRIER;
    c.move_block(0, 9..11, 4);
    let (ops, calls) = contents(&c);
    assert_eq!(ops[0], [0, 1, 2, 3, 9, 10, 4]);
    assert_eq!(ops[1], [5, 6, 7, 8, 11]);
    assert_eq!(calls, [10]);
    assert_eq!(
        c.units[0].stream[6][0],
        op::BARRIER,
        "the arrival still ends it"
    );
}

#[test]
fn no_record_crosses_a_chunk() {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    // A stream of WAITs with a five-entry record placed to straddle the
    // first chunk's end.
    let mut v = vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]; chunk - 2];
    let rec_len = record::len(record::GATHER);
    let mut rec = vec![[0u32; 8]; rec_len];
    rec[0][0] = record::GATHER;
    v.extend_from_slice(&rec);
    let out = chunked(&v);
    let at = out.iter().position(|e| e[0] == record::GATHER).unwrap();
    assert_eq!(at, chunk, "the record moved to the next chunk");
    assert!(out[chunk - 2..chunk].iter().all(|e| e[0] == op::WAIT));
    assert_eq!(out.len(), chunk + rec_len);
}

/// A region's `LAUNCH` and the `KERNEL_WAIT` that joins it, with more than a
/// chunk of mover entries between: they fall in different chunks, in order,
/// with their pairing (word 1, the generation) and every entry between
/// untouched. The firmware keeps the active generation across chunks.
#[test]
fn a_launch_and_its_wait_can_fall_in_different_chunks() {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let launch = [op::LAUNCH, 7, 16, 1, 32, 1, 48, 1];
    let wait = [op::KERNEL_WAIT, 7, 0, 0, 0, 0, 0, 0];
    let rec_len = record::len(record::GATHER);
    let mut stream = vec![launch];
    // Enough five-entry records to fill two chunks and a part.
    for tag in 0..(2 * chunk / rec_len + 3) {
        let mut rec = vec![[0u32; 8]; rec_len];
        rec[0] = [record::GATHER, tag as u32, 0, 0, 0, 0, 0, 0];
        stream.extend_from_slice(&rec);
    }
    stream.push(wait);
    let out = chunked(&stream);
    let at = |entry: [u32; 8]| out.iter().position(|e| *e == entry).unwrap();
    let (launched, waited) = (at(launch), at(wait));
    assert!(launched / chunk < waited / chunk, "{launched} {waited}");
    assert!(waited - launched > chunk);
    // Nothing was dropped or reordered: what is not padding is the stream.
    let kept: Vec<_> = out
        .iter()
        .filter(|e| **e != [op::WAIT, 0, 0, 0, 0, 0, 0, 0])
        .copied()
        .collect();
    assert_eq!(kept, stream);
    // No record starts in one chunk and ends in the next.
    let mut i = 0;
    while i < out.len() {
        let n = record::len(out[i][0]).max(1);
        assert_eq!(i / chunk, (i + n - 1) / chunk, "record at {i}");
        i += n;
    }
}

#[test]
fn a_composition_counts_records_once_and_padding_apart() {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let rec_len = record::len(record::GATHER);
    let poke = [op::POKE, 1, 2, 0, 0, 0, 0, 0];
    let mut stream = vec![poke, poke];
    // Records until one would straddle the first chunk's end, so there is padding.
    let records = chunk / rec_len + 1;
    for tag in 0..records {
        let mut rec = vec![[0u32; 8]; rec_len];
        rec[0] = [record::GATHER, tag as u32, 0, 0, 0, 0, 0, 0];
        stream.extend_from_slice(&rec);
    }
    let laid = chunked(&stream);
    let mix = Composition::of(&stream, laid.len());
    assert_eq!(mix.entries as usize, laid.len());
    assert_eq!(mix.padding as usize, laid.len() - stream.len());
    assert!(mix.padding > 0, "the stream was built to pad");
    // A five-entry record is one record, not five entries.
    assert_eq!(mix.heads[&record::GATHER] as usize, records);
    assert_eq!(mix.heads[&op::POKE], 2);
    assert_eq!(mix.heads.len(), 2);
    // Adding is a sum of every field.
    let mut total = mix.clone();
    total.add(&mix);
    assert_eq!(total.entries, 2 * mix.entries);
    assert_eq!(total.padding, 2 * mix.padding);
    assert_eq!(total.heads[&record::GATHER], 2 * mix.heads[&record::GATHER]);
}

/// The old construction of a stored region: the stream laid out, a copy given its calls'
/// sections, then put a word at a time into a zeroed buffer.
fn region_reference(
    uc: &UnitCapture,
    channel: u32,
    base: u64,
    offsets: &[u64],
    len: usize,
) -> Vec<u8> {
    let mut stream = uc.stream.clone();
    for (i, &at) in uc.pair_calls.iter().enumerate() {
        let entry = &mut stream[at];
        entry[1] = channel;
        entry[2] = (base + offsets[2 * i]) as u32;
        entry[4] = channel;
        entry[5] = (base + offsets[2 * i + 1]) as u32;
    }
    let words = chunked(&stream);
    let mut bytes = vec![0u8; len];
    let mut put = |at: u64, words: &[[u32; 8]]| {
        for (i, word) in words.iter().flatten().enumerate() {
            let at = at as usize + 4 * i;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    };
    put(0, &words);
    for (section, &at) in uc.pending_sections.iter().zip(offsets) {
        put(at, section);
    }
    bytes
}

/// [`encode_region`] writes the old construction's bytes into memory that held anything
/// (the staging ring), over streams of plain entries and records of every length, calls
/// anywhere (a record's head included) and out of stream order, and padding before records.
#[test]
fn a_region_encoded_in_place_is_the_old_construction() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m
    };
    let heads = [
        op::WAIT,
        op::READ,
        record::GATHER,
        record::GATHER_INDEXED,
        record::SCATTER,
        record::POKE_RUN,
    ];
    for case in 0..40 {
        let target = 1 + next(700) as usize;
        let mut stream: Vec<[u32; 8]> = Vec::new();
        let mut calls = Vec::new();
        while stream.len() < target {
            if next(5) == 0 {
                calls.push(stream.len());
                stream.push([op::PAIR_CALL, 0, 0, 7, 0, 0, 9, case]);
                continue;
            }
            let head = heads[next(heads.len() as u64) as usize];
            let n = record::len(head).max(1);
            for k in 0..n {
                let mut w = |j: u64| (next(1 << 32) as u32) ^ j as u32;
                let first = if k == 0 { head } else { w(0) };
                stream.push([first, w(1), w(2), w(3), w(4), w(5), w(6), w(7)]);
            }
        }
        // Out of stream order, as moving a block leaves them.
        if case % 3 == 1 {
            calls.reverse();
        }
        let sections: Vec<Vec<[u32; 8]>> = (0..2 * calls.len())
            .map(|k| {
                (0..1 + next(90) as usize)
                    .map(|j| [k as u32, j as u32, case, 1, 2, 3, 4, 5])
                    .collect()
            })
            .collect();
        let uc = UnitCapture {
            stream,
            pair_calls: calls,
            pending_sections: sections,
            ..Default::default()
        };
        let align = |b: u64| b.next_multiple_of(tt_isa::dram::ALIGN);
        let top = chunked_len(&uc.stream);
        assert_eq!(top, chunked(&uc.stream).len());
        let mut offsets = Vec::new();
        let mut end = align(top as u64 * dm::ENTRY_BYTES);
        for section in &uc.pending_sections {
            offsets.push(end);
            end = align(end + section.len() as u64 * dm::ENTRY_BYTES);
        }
        let len = end.next_multiple_of(dm::TILE_SLOT) as usize;
        let (channel, base) = (case % 8, 0x4_0000 + 64 * case as u64);
        let want = region_reference(&uc, channel, base, &offsets, len);
        let mut got = vec![0xa5u8; len];
        let new: Vec<_> = offsets.iter().map(|&at| SectionAt::New(at)).collect();
        encode_region(&uc, &|at| (channel, base + at), &new, &mut got);
        assert!(got == want, "case {case}: the encoded region differs");
    }
}

/// [`CallIndex`] finds what a scan of every call finds: each position's call, and the
/// sections' entries of the calls in a range (`residency::entries_with_sections`), over calls
/// in and out of stream order.
#[test]
fn a_call_index_is_a_scan_of_the_calls() {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut next = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m
    };
    for case in 0..60 {
        let len = 1 + next(300) as usize;
        let mut calls: Vec<usize> = (0..len).filter(|_| next(4) == 0).collect();
        if case % 2 == 1 {
            calls.reverse();
        }
        let uc = UnitCapture {
            stream: vec![[0; 8]; len],
            sections: (0..2 * calls.len()).map(|_| next(50) as u32).collect(),
            pair_calls: calls,
            ..Default::default()
        };
        let index = CallIndex::of(&uc);
        for at in 0..len + 2 {
            assert_eq!(
                index.get(at),
                uc.pair_calls.iter().position(|&p| p == at),
                "case {case}, at {at}"
            );
        }
        for _ in 0..40 {
            let a = next(len as u64 + 1) as usize;
            let b = a + next((len - a) as u64 + 1) as usize;
            let r = a..b;
            assert_eq!(
                r.len() as u64 + index.sections_in(&r),
                crate::residency::entries_with_sections(&uc, &r),
                "case {case}, {r:?}"
            );
        }
    }
}

fn expand_all(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        if entries[i][0] == op::LOOP {
            let consumed = dm::expand_loop(&entries[i..], |mut e, gen_off| {
                if matches!(e[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
                    e[1] = e[1].wrapping_add(gen_off);
                }
                out.push(e);
                Ok(())
            })
            .unwrap();
            i += consumed;
        } else {
            let n = dm::entry_span(entries[i]);
            out.extend_from_slice(&entries[i..i + n]);
            i += n;
        }
    }
    out
}

#[test]
fn compress_loops_round_trips_bit_for_bit() {
    // 1. Strided COPY_WORDS repeated 20 times -> single op::LOOP (saves 17 >= 16).
    let copies: Vec<[u32; 8]> = (0..20u32)
        .map(|r| {
            [
                op::COPY_WORDS,
                0x2_0000 + r * 64,
                0x3_0000 + r * 32,
                4,
                4,
                4,
                0,
                0,
            ]
        })
        .collect();
    let comp = compress_loops(&copies);
    assert_eq!(comp.len(), 3, "header + 1 delta + 1 body");
    assert_eq!(comp[0][0], op::LOOP);
    assert_eq!(expand_all(&comp), copies);

    // 2. POKE + KERNEL advancing gen_step = 1 across 10 iterations (saves 16 >= 16).
    let mb_arg = tt_isa::mailbox::role::Mailbox::of(1).arg(0) as u32;
    let mut pk = Vec::new();
    for r in 0..10u32 {
        pk.push([op::POKE, mb_arg, 100 + r * 7, 0, 0, 0, 0, 0]);
        pk.push([op::KERNEL, 10 + r, 0, 0, 0x14_2000, 16, 0, 0]);
    }
    let comp_pk = compress_loops(&pk);
    assert_eq!(comp_pk[0][0], op::LOOP);
    assert_eq!(comp_pk[0][4], 1, "gen_step inferred as 1");
    assert_eq!(comp_pk.len(), 4, "header + 1 delta + 2 body");
    assert_eq!(expand_all(&comp_pk), pk);

    // 3. Multi-entry READ_RUN (record::len == 3) with matching vs varying continuation word 0.
    let rr_ok: Vec<[u32; 8]> = (0..10u32)
        .flat_map(|r| {
            [
                [record::READ_RUN, 0, 0, 1, 0, 0, 0, 0],
                [0x1111, 0x100 + r * 64, 0x2_0000 + r * 64, 64, 0, 0, 0, 0],
                [0x2222, 0, 0, 0, 0, 0, 0, 0],
            ]
        })
        .collect();
    let comp_rr = compress_loops(&rr_ok);
    assert_eq!(comp_rr[0][0], op::LOOP);
    assert_eq!(expand_all(&comp_rr), rr_ok);

    let rr_bad: Vec<[u32; 8]> = (0..10u32)
        .flat_map(|r| {
            [
                [record::READ_RUN, 0, 0, 1, 0, 0, 0, 0],
                [
                    0x1111 + r,
                    0x100 + r * 64,
                    0x2_0000 + r * 64,
                    64,
                    0,
                    0,
                    0,
                    0,
                ],
                [0x2222, 0, 0, 0, 0, 0, 0, 0],
            ]
        })
        .collect();
    let comp_bad = compress_loops(&rr_bad);
    assert_eq!(comp_bad, rr_bad, "varying continuation w[0] cannot loop");

    // 4. Forbidden ops split runs; SKIP_IF suppresses looping until CB.
    let mut mixed = copies.clone();
    mixed.push([op::BARRIER, 1, 0, 0, 0, 0, 0, 0]);
    mixed.push([op::SKIP_IF, 0x2_0000, 1, 0, 0, 0, 0, 0]);
    mixed.extend_from_slice(&copies);
    mixed.push([op::CB, 0, 0, 0, 0, 0, 0, 0]);
    mixed.extend_from_slice(&copies);
    let comp_mixed = compress_loops(&mixed);
    assert_eq!(comp_mixed[0][0], op::LOOP);
    let skip_pos = comp_mixed.iter().position(|e| e[0] == op::SKIP_IF).unwrap();
    assert_eq!(comp_mixed[skip_pos + 1][0], op::COPY_WORDS);
    assert_eq!(comp_mixed.last().unwrap()[0], op::COPY_WORDS);
    assert_eq!(expand_all(&comp_mixed), mixed);

    // 5. Unprofitable short loop (saves < 16 entries) stays uncompressed.
    let short = copies[..12].to_vec();
    assert_eq!(compress_loops(&short), short);
}

/// Two blocks a turn of 22 entries each, a gather record of five among them, the halves' slots their
/// own and the references and counts stepping: one loop, as a bounded attention's reader keeps.
#[test]
fn a_body_of_two_blocks_folds() {
    let block = |b: u32| -> Vec<[u32; 8]> {
        let half = b % 2;
        let mut p = vec![
            [op::RELEASED, b + 1, 1, 0, 0, 0, 0, 0],
            [op::CB, 0, 0, 2, 0, 0, 0, 0],
            [op::WAIT_CREDIT, 0x1000 + 16 * half, 3 * b, 0, 0, 0, 0, 0],
        ];
        for t in 0..3 {
            let slot = 0x4_0000 + half * 0x1_0000 + t * 0x4000;
            p.push([record::GATHER, 0x800, 0x2_0000, slot, 0, 1, 0, 4]);
            p.extend([[7, 0, 0, 0, 0, 0, 0, 0]; 2]);
            p.push([9 + t, b * 0x4200, 0, 0, 0, 0, 0, 0]);
            p.push([1, 0, 0, 0, 0, 0, 0, 0]);
        }
        p.extend((0..3).map(|r| [op::CREDIT, r, 2, 0x1000, 1, 0, 0, 0]));
        p.push([op::CB, 0, 2, 2, 0, 0, 0, 0]);
        p
    };
    let flat: Vec<[u32; 8]> = (0..14).flat_map(block).collect();
    assert_eq!(flat.len(), 14 * 22);
    let folded = compress_loops(&flat);
    assert_eq!(folded[0][..3], [op::LOOP, 7, 44]);
    assert!(folded.len() <= dm::TRACE_CHUNK_ENTRIES as usize);
    assert_eq!(expand_all(&folded), flat);
}

#[test]
fn compress_unit_capture_remaps_pair_calls_and_reader_sections() {
    // Long (> 64 entries) reader section saves a 64-entry GDDR chunk fetch;
    // short (<= 64 entries) reader section is left flat.
    let loopable_big: Vec<[u32; 8]> = (0..70u32)
        .map(|r| {
            [
                op::COPY_WORDS,
                0x2_0000 + r * 64,
                0x3_0000 + r * 32,
                4,
                4,
                4,
                0,
                0,
            ]
        })
        .collect();
    let loopable_small: Vec<[u32; 8]> = loopable_big[..16].to_vec();
    let writer: Vec<[u32; 8]> = (0..70u32)
        .map(|r| [op::WRITE, 0, 0, r * 64, 0x3_0000 + r * 64, 64, 0, 0])
        .collect();
    let mut stream = Vec::new();
    stream.extend_from_slice(&loopable_big);
    let p0_at = stream.len();
    stream.push([
        op::PAIR_CALL,
        0,
        0,
        loopable_big.len() as u32,
        0,
        0,
        writer.len() as u32,
        0,
    ]);
    stream.extend_from_slice(&loopable_big);
    let p1_at = stream.len();
    stream.push([
        op::PAIR_CALL,
        0,
        0,
        loopable_small.len() as u32,
        0,
        0,
        writer.len() as u32,
        1,
    ]);
    // Reordered pair_calls (as move_block can produce).
    let mut uc = UnitCapture {
        stream: stream.clone(),
        pair_calls: vec![p1_at, p0_at],
        sections: vec![
            loopable_small.len() as u32,
            writer.len() as u32,
            loopable_big.len() as u32,
            writer.len() as u32,
        ],
        pending_sections: vec![
            loopable_small.clone(),
            writer.clone(),
            loopable_big.clone(),
            writer.clone(),
        ],
        ..Default::default()
    };
    compress_unit_capture(&mut uc);
    assert_eq!(uc.stream[uc.pair_calls[0]][0], op::PAIR_CALL);
    assert_eq!(uc.stream[uc.pair_calls[0]][7], 1);
    assert_eq!(uc.stream[uc.pair_calls[1]][0], op::PAIR_CALL);
    assert_eq!(uc.stream[uc.pair_calls[1]][7], 0);
    // Short reader section (pair 0) stays flat; long reader section (pair 1) compresses.
    assert_eq!(uc.pending_sections[0], loopable_small);
    assert_eq!(uc.sections[0], loopable_small.len() as u32);
    assert_eq!(uc.stream[uc.pair_calls[0]][3], loopable_small.len() as u32);
    assert_eq!(uc.pending_sections[2].len(), 3);
    assert_eq!(uc.sections[2], 3);
    assert_eq!(uc.stream[uc.pair_calls[1]][3], 3);
    assert_eq!(expand_all(&uc.pending_sections[2]), loopable_big);
    // Writer sections (odd) stay untouched.
    assert_eq!(uc.pending_sections[1], writer);
    assert_eq!(uc.pending_sections[3], writer);
    assert_eq!(expand_all(&uc.stream)[0..70], loopable_big[..]);
    assert!(uc.stream.len() < stream.len());
}
