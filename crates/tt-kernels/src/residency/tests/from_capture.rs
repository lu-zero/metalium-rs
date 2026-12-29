//! A capture's graph, its index of addresses, and a capture held to its plan.

use super::*;

use tt_isa::dm::op;

use super::super::index::TimedIndex;
use super::super::repeats::period_hashed;
use crate::trace::UnitCapture;

/// A move's kind: a gather's operand by where it lands, a run's by its flags, an index's rows.
#[test]
fn a_moves_kind_is_told_by_its_record() {
    use access::*;
    use tt_isa::dm::{op, record};
    let read = |to: u32| [op::READ, 0, 0, 0, to, 64, 0, 0];
    // `A` lands at 0x1000 and up, `B` at 0x8000 and up; and the other way round.
    let mut gather = [0u32; 8];
    gather[0] = record::GATHER;
    (gather[2], gather[3]) = (0x1000, 0x8000);
    assert_eq!(of(Some(gather), read(0x1040)), GATHER_A);
    assert_eq!(of(Some(gather), read(0x8040)), GATHER_B);
    (gather[2], gather[3]) = (0x8000, 0x1000);
    assert_eq!(of(Some(gather), read(0x8040)), GATHER_A);
    assert_eq!(of(Some(gather), read(0x1040)), GATHER_B);
    let mut run = [0u32; 8];
    run[0] = record::READ_RUN;
    for (flags, kind) in [
        (0, PLAIN),
        (1, BROADCAST),
        (2, BROADCAST),
        (8, TRANSPOSED),
        (4, COLUMN),
    ] {
        run[4] = flags;
        assert_eq!(of(Some(run), read(0)), kind, "flags {flags}");
    }
    let mut rows = [0u32; 8];
    rows[0] = record::SELECT_ROWS;
    assert_eq!(of(Some(rows), read(0)), ROWS);
    assert_eq!(of(None, read(0)), PLAIN);
    assert_eq!(
        of(None, [op::READ_TRANSPOSED, 0, 0, 0, 0, 64, 0, 0]),
        TRANSPOSED
    );
}

/// The other card writes a landing tensor, and this card's E1 reads a sent one, unordered with
/// this card's ops but by the exchanges: no op's tensor takes a landing's slots, no landing an
/// op's or one freed since the last exchange, nothing a sent one's until two exchanges on, and
/// no landing the first exchange's.
#[test]
fn a_capture_reuses_what_crosses_only_once_the_other_card_is_past_it() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_pool();
    let n = alloc.channel_count();
    let base = |p: &Slots| p.extents().next().unwrap().1;
    // One exchange: a part made and sent, the other's landed, both read and freed.
    let exchange = |alloc: &mut crate::tensor::DramAlloc| {
        let part = alloc.alloc(n).unwrap();
        let land = alloc.landing(0, |a| a.alloc(n)).unwrap();
        alloc.note_exchange(&[(0, vec![&part], true)]);
        assert!(alloc.give_to_pool(&part) && alloc.give_to_pool(&land));
        (base(&part), base(&land))
    };
    let turns: Vec<(u64, u64)> = (0..9).map(|_| exchange(&mut alloc)).collect();
    let (parts, lands): (Vec<_>, Vec<_>) = turns.into_iter().unzip();
    assert!(
        parts.iter().all(|p| !lands.contains(p)),
        "{parts:?} {lands:?}"
    );
    for w in [&parts, &lands].iter().flat_map(|x| x.windows(2)) {
        assert_ne!(w[0], w[1], "{parts:?} {lands:?}");
    }
    assert!(!lands[1..].contains(&lands[0]), "the next replay's first");
    // Reused at all: two landings in turn beside the first's, and two parts.
    let count = |x: &[u64]| x.iter().collect::<std::collections::BTreeSet<_>>().len();
    assert_eq!(
        (count(&lands), count(&parts)),
        (3, 2),
        "{parts:?} {lands:?}"
    );
    // The trace keeps every slot it took.
    let kept = alloc.take_pool();
    let kept = kept.own.bytes() + kept.exchanged.iter().map(|r| r.2).sum::<u64>();
    assert_eq!(kept, 5 * n as u64 * tt_isa::dm::TILE_SLOT);
}

/// A card between two others (a gather round a ring): each neighbour's exchanges are counted
/// apart, and what one brought and the other was sent on takes the first's next data only once
/// the second has it.
#[test]
fn a_card_with_two_neighbours_counts_each_apart() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_pool();
    let n = alloc.channel_count();
    let base = |p: &Slots| p.extents().next().unwrap().1;
    let part = alloc.alloc(n).unwrap();
    let swap = |alloc: &mut crate::tensor::DramAlloc, side| {
        alloc.note_exchange(&[(side, vec![&part], true)]);
    };
    // Past each neighbour's first exchange, whose landings are never reused.
    swap(&mut alloc, 0);
    swap(&mut alloc, 1);
    // Neighbour 0 brings a part, which goes on to neighbour 1 and is freed.
    let from_0 = alloc.landing(0, |a| a.alloc(n)).unwrap();
    swap(&mut alloc, 0);
    alloc.note_exchange(&[(1, vec![&from_0], true)]);
    assert!(alloc.give_to_pool(&from_0));
    let at = |alloc: &mut crate::tensor::DramAlloc, side| {
        let p = alloc.landing(side, |a| a.alloc(n)).unwrap();
        base(&p)
    };
    // However many exchanges pass with neighbour 0 alone, neighbour 1 may still be without it.
    for _ in 0..4 {
        swap(&mut alloc, 0);
        assert_ne!(at(&mut alloc, 0), base(&from_0));
    }
    // Neighbour 1 has it once the next exchange with it is over; neighbour 0 writes there only
    // after another exchange of its own, which orders that.
    swap(&mut alloc, 1);
    assert_ne!(at(&mut alloc, 0), base(&from_0));
    swap(&mut alloc, 0);
    assert_eq!(at(&mut alloc, 0), base(&from_0));
    // A part sent both ways is the pool's only once both have it.
    let both = alloc.alloc(n).unwrap();
    alloc.note_exchange(&[(1, vec![&both], true), (0, vec![&both], true)]);
    assert!(alloc.give_to_pool(&both));
    swap(&mut alloc, 0);
    assert_ne!(base(&alloc.alloc(n).unwrap()), base(&both));
    swap(&mut alloc, 1);
    assert_eq!(base(&alloc.alloc(n).unwrap()), base(&both));
}

/// One exchange with both neighbours (a gather's step) rings the first while it still waits for
/// the second: that the second has what was passed on is news to the first only by the exchange
/// after, in whichever order the op's sends are named.
#[test]
fn an_exchange_with_both_neighbours_tells_neither_of_the_other() {
    for order in [[0, 1], [1, 0]] {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_pool();
        let n = alloc.channel_count();
        let base = |p: &Slots| p.extents().next().unwrap().1;
        let part = alloc.alloc(n).unwrap();
        let both = |alloc: &mut crate::tensor::DramAlloc, up: &Slots| {
            // Neighbour 1 is sent `up`, neighbour 0 the card's own part.
            let sends = order.map(|side| (side, vec![[&part, up][side]], true));
            alloc.note_exchange(&sends);
        };
        both(&mut alloc, &part);
        let landed = alloc.landing(0, |a| a.alloc(n)).unwrap();
        both(&mut alloc, &part);
        both(&mut alloc, &landed);
        assert!(alloc.give_to_pool(&landed));
        let at = |alloc: &mut crate::tensor::DramAlloc| {
            let p = alloc.landing(0, |a| a.alloc(n)).unwrap();
            base(&p)
        };
        assert_ne!(at(&mut alloc), base(&landed), "{order:?}: being sent on");
        both(&mut alloc, &part);
        assert_ne!(at(&mut alloc), base(&landed), "{order:?}: untold");
        both(&mut alloc, &part);
        assert_eq!(at(&mut alloc), base(&landed), "{order:?}");
    }
}

/// A tensor sent in the last exchange out of other traces' scratch and given back before the capture
/// ends outlives it there, since the other card may still read it, but nobody holds it: it has no
/// serial to wait for. One its caller holds has.
#[test]
fn what_was_sent_last_from_shared_scratch_outlives_the_capture_unheld() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let n = alloc.channel_count();
    let lent = 64 * tt_isa::dm::TILE_SLOT;
    let shared = crate::scratch::Ranges::of((0..n).map(|c| (c, 1 << 20, lent)));
    alloc.start_log();
    alloc.start_pool_over(&shared, Default::default());
    let sent = [0, 1].map(|_| {
        let part = alloc.alloc(n).unwrap();
        alloc.note_exchange(&[(0, vec![&part], true)]);
        assert!(alloc.give_to_pool(&part));
        part
    });
    let held = alloc.alloc(n).unwrap();
    let mut outlived = alloc.take_pool().outlived;
    outlived.sort_by_key(|o| o.1);
    // The first is the pool's again: an exchange came after it.
    let _ = sent;
    assert_eq!(outlived, [(None, 1), (Some(held.serial()), 2)]);
}

/// A capture that reuses its GDDR (`DramAlloc::start_pool`): `a` freed into the pool beside
/// the tensor before it, `b` allocated over both from the lower base. Grown op by op, the index
/// names `a` at `a`'s address before `b` is allocated and `b` after; `a`'s extent, which
/// starts nearer the address, is dead once `b` overlaps it.
#[test]
fn an_address_is_the_tensor_that_held_it_at_the_op() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    alloc.start_pool();
    let n = alloc.channel_count();
    let p = alloc.alloc(n).unwrap();
    let a = alloc.alloc(n).unwrap();
    assert!(alloc.give_to_pool(&p) && alloc.give_to_pool(&a));
    let b = alloc.alloc(2 * n).unwrap();
    let log = alloc.take_log();
    let at = |q: &Slots| {
        let (c, base, _) = q.extents().next().unwrap();
        (u32::from(c), base as u32)
    };
    let (channel, offset) = at(&a);
    assert!(at(&b).1 < offset, "b starts below a, over p's slots");
    let mut index = Index::default();
    index.extend(&log[..2]);
    assert_eq!(index.find(channel, offset), Some((1, 0)), "a, before b");
    index.extend(&log[..3]);
    assert_eq!(
        index.find(channel, offset),
        Some((2, n as u32)),
        "b's second slot, once b is allocated"
    );
    assert_eq!(index.find(at(&p).0, at(&p).1), Some((2, 0)));
}

/// `period_hashed` produces the exact same `Period` as `period` over empty, short, periodic,
/// tied, and random long-string sequences.
#[test]
fn period_hashed_matches_period() {
    let cases: Vec<Vec<String>> = vec![
        vec![],
        vec!["a".into()],
        vec!["a".into(), "b".into(), "c".into(), "d".into()],
        vec!["a".into(); 10],
        ["h", "a", "b", "c", "a", "b", "c", "a", "b", "c", "t"]
            .into_iter()
            .map(String::from)
            .collect(),
    ];
    for sigs in cases {
        assert_eq!(period_hashed(&sigs), period(&sigs), "{sigs:?}");
    }
    // Long (~600-byte) repeating and partially perturbed signatures.
    let mut s = 0x517cc1b727220a95u64;
    let mut next = move |m: u64| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) % m.max(1)
    };
    for seed in 0..40 {
        let body = 3 + (seed % 7);
        let repeats = 2 + (seed % 5);
        let pad = "x".repeat(580);
        let mut sigs = vec![format!("head|{pad}")];
        for r in 0..repeats {
            for j in 0..body {
                let vary = if next(12) == 0 { r } else { 0 };
                sigs.push(format!("op_{j}_{vary}|{pad}|[1, 2, 3, {j}]"));
            }
        }
        sigs.push(format!("tail|{pad}"));
        let refs: Vec<&str> = sigs.iter().map(String::as_str).collect();
        assert_eq!(period_hashed(&refs), period(&refs), "seed {seed}");
    }
}

/// `TimedIndex::snapshot_at(L)` matches sequential `Index::extend(&log[..L])` at every prefix
/// `L` across pool reuse (splitting, coalescing, and partial overlaps) and `find_cached`.
#[test]
fn timed_index_snapshots_match_sequential_under_pool_reuse() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    alloc.start_pool();
    let n = alloc.channel_count();
    let a = alloc.alloc(n).unwrap();
    let b = alloc.alloc(2 * n).unwrap();
    let c = alloc.alloc(n).unwrap();
    assert!(alloc.give_to_pool(&a) && alloc.give_to_pool(&b));
    // Coalesced over `a` + `b`.
    let d = alloc.alloc(3 * n).unwrap();
    assert!(alloc.give_to_pool(&d));
    // Split back into smaller allocations over `d`.
    let e = alloc.alloc(n).unwrap();
    let f = alloc.alloc(n).unwrap();
    assert!(alloc.give_to_pool(&c));
    let g = alloc.alloc(2 * n).unwrap();
    let _keep = (e, f, g);
    let log = alloc.take_log();
    let timed = TimedIndex::build(&log);

    // Collect all probe points: bases, midpoints, ends, and out-of-bounds offsets.
    let mut probes: Vec<(u32, u32)> = vec![(0, 0), (0, u32::MAX), (99, 0)];
    for p in &log {
        for (ch, base, bytes) in p.extents() {
            let ch = u32::from(ch);
            probes.push((ch, base.saturating_sub(16) as u32));
            probes.push((ch, base as u32));
            probes.push((ch, (base + 64) as u32));
            probes.push((ch, (base + bytes - 1) as u32));
            probes.push((ch, (base + bytes) as u32));
        }
    }

    let mut seq = Index::default();
    for l in 0..=log.len() {
        seq.extend(&log[..l]);
        let snap = timed.snapshot_at(l);
        let mut cache = [None; 16];
        for &(ch, off) in &probes {
            let want = seq.locate(ch, off);
            assert_eq!(snap.locate(ch, off), want, "L={l} ch={ch} off={off:#x}");
            assert_eq!(
                snap.find_cached(ch, off, &mut cache),
                want.map(|(t, tile, _)| (t, tile)),
                "cached L={l} ch={ch} off={off:#x}"
            );
        }
    }
}

fn make_test_op_one(
    label: &'static str,
    what: &'static str,
    range: std::ops::Range<usize>,
    allocs: usize,
    shape: u64,
) -> crate::trace::OpRecord {
    make_test_op(
        label,
        what,
        std::iter::once(range).collect::<Vec<_>>(),
        allocs,
        shape,
    )
}

fn make_test_op(
    label: &'static str,
    what: &'static str,
    entries: impl Into<Vec<std::ops::Range<usize>>>,
    allocs: usize,
    shape: u64,
) -> crate::trace::OpRecord {
    crate::trace::OpRecord {
        what,
        label,
        section: "",
        sections_crossed: 0,
        entries: entries.into(),
        barrier: true,
        stamps: [0; crate::profile_mode::DETAILS],
        stamps_over: [0; crate::profile_mode::DETAILS],
        bytes: Default::default(),
        unit_bytes: Vec::new(),
        ahead: Vec::new(),
        ahead_waits: Vec::new(),
        l1_top: tt_isa::l1::DATA.base + 4096,
        l1_need: tt_isa::l1::DATA.base + 4096,
        shape,
        allocs,
        writes_unread: Vec::new(),
        programs: Vec::new(),
        distinct: [0; 2],
        reuse: Default::default(),
        traffic: Default::default(),
        made_by: Vec::new(),
        products: Vec::new(),
        desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
        cost: Default::default(),
    }
}

fn make_test_capture(
    units: Vec<UnitCapture>,
    ops: Vec<crate::trace::OpRecord>,
    freed: Vec<Slots>,
    pooled: Vec<Slots>,
) -> Capture {
    Capture {
        epoch: 0,
        serial: 0,
        barriers_base: 0,
        barriers: 0,
        barrier_ops: 0,
        units,
        freed,
        ops,
        failed: None,
        measured: Default::default(),
        scattered: false,
        crowded: false,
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
        pooled,
        pool: Default::default(),
        within: false,
    }
}

fn assert_same_graph(a: &Graph, b: &Graph, what: &str) {
    assert_eq!(a.unattributed, b.unattributed, "{what}: unattributed");
    assert_eq!(a.ops.len(), b.ops.len(), "{what}: ops len");
    for (k, (oa, ob)) in a.ops.iter().zip(&b.ops).enumerate() {
        assert_eq!(oa.label, ob.label, "{what}: op {k} label");
        assert_eq!(oa.what, ob.what, "{what}: op {k} what");
        assert_eq!(oa.signature, ob.signature, "{what}: op {k} signature");
        assert_eq!(oa.l1_top, ob.l1_top, "{what}: op {k} l1_top");
        assert_eq!(oa.l1_need, ob.l1_need, "{what}: op {k} l1_need");
        assert_eq!(oa.tensors, ob.tensors, "{what}: op {k} tensors");
        assert_eq!(oa.external, ob.external, "{what}: op {k} external");
    }
    assert_eq!(a.tensors.len(), b.tensors.len(), "{what}: tensors len");
    for (t, (ta, tb)) in a.tensors.iter().zip(&b.tensors).enumerate() {
        assert_eq!(ta.tiles, tb.tiles, "{what}: tensor {t} tiles");
        assert_eq!(
            ta.slot_bytes, tb.slot_bytes,
            "{what}: tensor {t} slot_bytes"
        );
        assert_eq!(ta.internal, tb.internal, "{what}: tensor {t} internal");
        assert_eq!(ta.agent, tb.agent, "{what}: tensor {t} agent");
        assert_eq!(ta.uses, tb.uses, "{what}: tensor {t} uses");
    }
}

/// Parallel `Graph::from_capture_as_threads` (4 threads) matches sequential (1 thread) with
/// pool reuse, `PAIR_CALL` sections, `by_owner = true` holes and ahead ranges, external moves,
/// and an agent op.
#[test]
fn parallel_from_capture_matches_sequential_with_reuse_and_by_owner() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let ext = alloc.alloc(alloc.channel_count()).unwrap();
    alloc.start_log();
    alloc.start_pool();
    let n = alloc.channel_count();
    let t0 = alloc.alloc(n).unwrap();
    let t1 = alloc.alloc(n).unwrap();
    assert!(alloc.give_to_pool(&t0));
    // `t2` reuses `t0`'s GDDR slots.
    let t2 = alloc.alloc(n).unwrap();
    let t3 = alloc.alloc(n).unwrap();
    let log = alloc.take_log();
    let addr = |p: &Slots| {
        let (c, base, _) = p.extents().next().unwrap();
        (u32::from(c), base as u32)
    };
    let (ec, eo) = addr(&ext);
    let (c0, o0) = addr(&t0);
    let (c1, o1) = addr(&t1);
    let (c2, o2) = addr(&t2);
    let (c3, o3) = addr(&t3);
    assert_eq!((c0, o0), (c2, o2), "t2 reuses t0's slots");

    let read = |c: u32, o: u32| [op::READ, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
    let write = |c: u32, o: u32| [op::WRITE, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];

    // Unit 0: op 0 writes t0 (and holds op 2's moved-ahead read of ext inside its range),
    // op 1 reads t0 + writes t1 via PAIR_CALL, op 2 reads t1 + writes t2 (after reuse),
    // op 3 reads t2 + writes t3 (with agent touching t3).
    let u0 = UnitCapture {
        stream: vec![
            write(c0, o0),
            read(ec, eo), // op 2's ahead range sitting inside op 0's entries
            wait,
            [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
            read(c1, o1),
            write(c2, o2),
            read(c2, o2),
            write(c3, o3),
        ],
        pair_calls: vec![3],
        sections: vec![1, 1],
        pending_sections: vec![vec![read(c0, o0)], vec![write(c1, o1)]],
        ..Default::default()
    };
    let u1 = UnitCapture {
        stream: vec![wait, read(c0, o0), read(c1, o1), read(c2, o2)],
        ..Default::default()
    };
    let mut op0 = make_test_op("l0", "w0", vec![0..3, 0..1], 1, 1);
    let op1 = make_test_op("l1", "w1", vec![3..4, 1..2], 2, 2);
    let mut op2 = make_test_op("l2", "w2", vec![4..6, 2..3], 3, 3);
    op2.ahead.push((0, 1..2)); // moved inside op0 on unit 0
    let mut op3 = make_test_op("l3", "w3", vec![6..8, 3..4], 4, 4);
    let mut desc = crate::graph::OpDesc::test();
    desc.agent = Some("e1");
    desc.writes.push(crate::graph::Declared::of(&t3));
    op3.desc = std::sync::Arc::new(desc);
    op0.label = "head";

    let c = make_test_capture(
        vec![u0, u1],
        vec![op0, op1, op2, op3],
        vec![(*t1).clone()],
        vec![(*t0).clone()],
    );

    // Verify signatures match format! reference.
    let sigs = signatures(&c);
    assert_eq!(sigs[0], "head|w0|[3, 1]");
    assert_eq!(sigs[1], "l1|w1|[3, 1]"); // 1 PAIR_CALL + 2 section entries on u0

    for by_owner in [false, true] {
        let g1 = Graph::from_capture_as_threads(&c, &log, by_owner, 1);
        let g4 = Graph::from_capture_as_threads(&c, &log, by_owner, 4);
        assert_same_graph(&g1, &g4, &format!("by_owner={by_owner}"));
        // Internal: t0 (pooled) and t1 (freed) are internal; t2 and t3 are not.
        assert!(g4.tensors[0].internal && g4.tensors[1].internal);
        assert!(!g4.tensors[2].internal && !g4.tensors[3].internal);
        // Reuse: op 0/1 touch t0; op 2/3 touch t2 at the same GDDR offset.
        assert_eq!(
            g4.tensors[0].uses.iter().map(|u| u.op).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            g4.tensors[2].uses.iter().map(|u| u.op).collect::<Vec<_>>(),
            [2, 3]
        );
        // Agent mark on t3 only.
        assert!(!g4.tensors[0].agent && g4.tensors[3].agent);
        // External read of `ext` moves from op 0 (stream order) to op 2 (by_owner).
        if by_owner {
            assert_eq!(g4.ops[0].external[0], 0);
            assert_eq!(g4.ops[2].external[0], SLOT);
        } else {
            assert_eq!(g4.ops[0].external[0], SLOT);
            assert_eq!(g4.ops[2].external[0], 0);
        }
    }
}

/// Lean `Applied::verify` matches full-graph verification across clean planned captures, pool
/// reuse of resident slots by non-resident tensors, leaked resident/dropped moves (including
/// inside `PAIR_CALL`), and multi-thread chunking.
#[test]
fn lean_verify_matches_full_graph_with_reuse_and_dropped() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    alloc.start_pool();
    let n = alloc.channel_count();
    let t0 = alloc.alloc(n).unwrap(); // resident
    let t1 = alloc.alloc(n).unwrap(); // dropped (never read)
    assert!(alloc.give_to_pool(&t0));
    let t2 = alloc.alloc(n).unwrap(); // non-resident output reusing t0's GDDR slots!
    let log = alloc.take_log();
    let addr = |p: &Slots| {
        let (c, base, _) = p.extents().next().unwrap();
        (u32::from(c), base as u32)
    };
    let (c0, o0) = addr(&t0);
    let (c1, o1) = addr(&t1);
    let (c2, o2) = addr(&t2);
    assert_eq!((c0, o0), (c2, o2), "t2 reuses t0's slots");

    let read = |c: u32, o: u32| [op::READ, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
    let write = |c: u32, o: u32| [op::WRITE, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
    let l1_op = [op::WRITE_L1, 1, 2, 0x4_0000, 0x4_0000, SLOT as u32, 0, 0];

    // Plan pass: op 0 writes t0 and t1; op 1 reads t0; op 2 writes t2 (output); op 3 reads t2.
    let plan_cap = make_test_capture(
        vec![UnitCapture {
            stream: vec![
                write(c0, o0),
                write(c1, o1),
                read(c0, o0),
                write(c2, o2),
                read(c2, o2),
            ],
            ..Default::default()
        }],
        vec![
            make_test_op_one("a", "w", 0..2, 2, 10),
            make_test_op_one("b", "r", 2..3, 2, 20),
            make_test_op_one("c", "w", 3..4, 3, 30),
            make_test_op_one("d", "r", 4..5, 3, 40),
        ],
        vec![(*t1).clone()],
        vec![(*t0).clone()],
    );
    let g = Graph::from_capture(&plan_cap, &log);
    let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, u| u.plain);
    assert!(matches!(plan.place[0], Place::Resident { .. }));
    assert!(plan.dropped.contains(&1));
    assert_eq!(plan.place[2], Place::Gddr(Reason::Output));
    let applied = Applied::new(
        g,
        plan,
        vec![10, 20, 30, 40],
        tt_isa::l1::DATA.end - (96 << 10),
        vec![(1, 2)],
    )
    .unwrap();

    let reference_verify = |c: &Capture| -> Result<(), String> {
        let gg = Graph::from_capture(c, &log);
        if let Some(t) = applied
            .plan
            .resident()
            .chain(applied.plan.dropped.iter().copied())
            .find(|&t| !gg.tensors[t].uses.is_empty())
        {
            return Err(format!(
                "resident tensor {t} still moves through GDDR, at op {}",
                gg.tensors[t].uses[0].op
            ));
        }
        Ok(())
    };

    // 1) Clean planned capture: t0/t1 moves replaced by L1; t2 still moves through GDDR at the
    //    SAME address t0 used to occupy, after t2 overwrote t0 -> must pass.
    let clean = make_test_capture(
        vec![UnitCapture {
            stream: vec![l1_op, l1_op, write(c2, o2), read(c2, o2)],
            ..Default::default()
        }],
        vec![
            make_test_op_one("a", "w", 0..1, 2, 10),
            make_test_op_one("b", "r", 1..2, 2, 20),
            make_test_op_one("c", "w", 2..3, 3, 30),
            make_test_op_one("d", "r", 3..4, 3, 40),
        ],
        vec![(*t1).clone()],
        vec![(*t0).clone()],
    );
    assert_eq!(applied.verify_threads(&clean, &log, 1), Ok(()));
    assert_eq!(applied.verify_threads(&clean, &log, 4), Ok(()));
    assert_eq!(reference_verify(&clean), Ok(()));

    // The same moves, and `t0` (resident) or `t1` (dropped) kept past the capture: its reader
    // would find what GDDR held before.
    let again = |freed: Vec<Slots>, pooled: Vec<Slots>, agent: Option<&Slots>| {
        let mut ops = vec![
            make_test_op_one("a", "w", 0..1, 2, 10),
            make_test_op_one("b", "r", 1..2, 2, 20),
            make_test_op_one("c", "w", 2..3, 3, 30),
            make_test_op_one("d", "r", 3..4, 3, 40),
        ];
        if let Some(p) = agent {
            let mut desc = crate::graph::OpDesc::test();
            desc.agent = Some("e1");
            desc.reads.push(crate::graph::Declared::of(p));
            ops[1].desc = std::sync::Arc::new(desc);
        }
        let unit = UnitCapture {
            stream: vec![l1_op, l1_op, write(c2, o2), read(c2, o2)],
            ..Default::default()
        };
        let c = make_test_capture(vec![unit], ops, freed, pooled);
        applied.verify_threads(&c, &log, 1)
    };
    let (f, p) = (vec![(*t1).clone()], vec![(*t0).clone()]);
    assert_eq!(
        again(f.clone(), p.clone(), None),
        Ok(()),
        "as the clean one"
    );
    let outlives = |t: usize| {
        Err(format!(
            "tensor {t}, never in GDDR by the plan, outlives the capture"
        ))
    };
    assert_eq!(again(f.clone(), vec![], None), outlives(0));
    assert_eq!(again(vec![], p.clone(), None), outlives(1));
    // Or read by the other card's E1 while the capture runs.
    let sent = |t: usize| {
        Err(format!(
            "tensor {t}, never in GDDR by the plan, is moved by e1 at op 1"
        ))
    };
    assert_eq!(again(f.clone(), p.clone(), Some(&t0)), sent(0));
    assert_eq!(again(f, p, Some(&t1)), sent(1));

    // 2) Dropped tensor t1 leaks at op 0, resident tensor t0 leaks at op 1 via PAIR_CALL:
    //    resident() comes before dropped, so t0 at op 1 must be reported.
    let both_leak = make_test_capture(
        vec![UnitCapture {
            stream: vec![
                write(c1, o1),
                [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
                write(c2, o2),
                read(c2, o2),
            ],
            pair_calls: vec![1],
            sections: vec![1, 0],
            pending_sections: vec![vec![read(c0, o0)], vec![]],
            ..Default::default()
        }],
        vec![
            make_test_op_one("a", "w", 0..1, 2, 10),
            make_test_op_one("b", "r", 1..2, 2, 20),
            make_test_op_one("c", "w", 2..3, 3, 30),
            make_test_op_one("d", "r", 3..4, 3, 40),
        ],
        vec![(*t1).clone()],
        vec![(*t0).clone()],
    );
    let want_err = reference_verify(&both_leak);
    assert_eq!(
        want_err,
        Err("resident tensor 0 still moves through GDDR, at op 1".into())
    );
    assert_eq!(applied.verify_threads(&both_leak, &log, 1), want_err);
    assert_eq!(applied.verify_threads(&both_leak, &log, 4), want_err);

    // 3) Only dropped tensor t1 leaks at op 2 (still live at allocs=3): reported.
    let dropped_leak = make_test_capture(
        vec![UnitCapture {
            stream: vec![l1_op, l1_op, write(c1, o1), read(c2, o2)],
            ..Default::default()
        }],
        vec![
            make_test_op_one("a", "w", 0..1, 2, 10),
            make_test_op_one("b", "r", 1..2, 2, 20),
            make_test_op_one("c", "w", 2..3, 3, 30),
            make_test_op_one("d", "r", 3..4, 3, 40),
        ],
        vec![(*t1).clone()],
        vec![(*t0).clone()],
    );
    let want_err = reference_verify(&dropped_leak);
    assert_eq!(
        want_err,
        Err("resident tensor 1 still moves through GDDR, at op 2".into())
    );
    assert_eq!(applied.verify_threads(&dropped_leak, &log, 1), want_err);
    assert_eq!(applied.verify_threads(&dropped_leak, &log, 4), want_err);
}

/// `Applied::check_op` skips already-verified `allocs` prefixes within one capture, catches
/// newly allocated mismatches, and re-checks from 0 when reused on a new capture or cloned.
#[test]
fn check_op_incremental_allocs_and_reuse_across_captures() {
    use crate::tensor::Step;

    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    let n = alloc.channel_count();
    let t0 = alloc.alloc(n).unwrap();
    let t1 = alloc.alloc(2 * n).unwrap();
    let log = alloc.take_log();
    let addr = |p: &Slots| {
        let (c, base, _) = p.extents().next().unwrap();
        (u32::from(c), base as u32)
    };
    let (c0, o0) = addr(&t0);
    let (c1, o1) = addr(&t1);
    let w0 = [op::WRITE, c0, 0, o0, 0x4_0000, SLOT as u32, 0, 0];
    let r0 = [op::READ, c0, 0, o0, 0x4_0000, SLOT as u32, 0, 0];
    let w1 = [op::WRITE, c1, 0, o1, 0x4_0000, SLOT as u32, 0, 0];

    let plan_cap = make_test_capture(
        vec![UnitCapture {
            stream: vec![w0, r0, w1],
            ..Default::default()
        }],
        vec![
            make_test_op_one("a", "w", 0..1, 1, 1),
            make_test_op_one("b", "rw", 1..3, 2, 2),
        ],
        vec![(*t0).clone()],
        vec![],
    );
    let g = Graph::from_capture(&plan_cap, &log);
    let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, u| u.plain);
    let applied = Applied::new(
        g,
        plan,
        vec![1, 2],
        tt_isa::l1::DATA.end - (96 << 10),
        vec![(1, 2)],
    )
    .unwrap();

    let step = |entries: Vec<[u32; 8]>| {
        vec![vec![Step::List {
            what: "test",
            entries,
        }]]
    };

    // First capture: op 0 with log[..1], then op 1 with log[..2].
    let mut idx = Index::default();
    idx.extend(&log[..1]);
    applied
        .check_op(&idx, &log[..1], 0, &step(vec![w0]))
        .unwrap();
    idx.extend(&log[..2]);
    applied
        .check_op(&idx, &log[..2], 1, &step(vec![r0, w1]))
        .unwrap();

    // New allocation mismatch at op 1 (wrong tiles on tensor 1) must be caught.
    let bad_t1 = alloc.alloc(n).unwrap(); // n tiles instead of 2*n
    let bad_log = vec![log[0].clone(), (*bad_t1).clone()];
    let mut bad_idx = Index::default();
    bad_idx.extend(&bad_log);
    let err = applied
        .check_op(&bad_idx, &bad_log, 1, &step(vec![r0, w1]))
        .unwrap_err();
    assert_eq!(err, "op 1: tensor 1 is not the plan's");

    // Reusing the same `Applied` on a new capture starting at k = 0 with a bad tensor 0
    // must re-check from 0 and reject it.
    let bad_t0 = alloc.alloc(2 * n).unwrap();
    let bad_first = vec![(*bad_t0).clone()];
    let mut bad_idx0 = Index::default();
    bad_idx0.extend(&bad_first);
    let err = applied
        .check_op(&bad_idx0, &bad_first, 0, &step(vec![w0]))
        .unwrap_err();
    assert_eq!(err, "op 0: tensor 0 is not the plan's");

    // Cloning resets the cached prefix.
    let cloned = applied.clone();
    assert_eq!(
        cloned
            .check_op(&bad_idx0, &bad_first, 0, &step(vec![w0]))
            .unwrap_err(),
        "op 0: tensor 0 is not the plan's"
    );
}
