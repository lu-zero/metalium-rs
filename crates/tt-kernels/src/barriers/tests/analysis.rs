//! Each kind of dependency keeps its barrier, and the analysis is its reference.

use super::*;

use std::collections::BTreeSet;

use tt_isa::dm::{op, record};

use super::super::access::{indexed, Access, Placed, Space};
use crate::trace::Capture;

/// The mesh's exchange op on unit 0 (`crate::mesh`): its bell lets the E1 read what the
/// other units wrote, and its arrival wait stands for what the other card's E1 wrote, so the
/// barriers on both sides are kept; analysed as unit 0's own L1 they were pruned (run
/// `1795981347`).
#[test]
fn a_mesh_exchange_keeps_the_barriers_on_both_sides() {
    let _probes = PROBES.write().unwrap_or_else(|e| e.into_inner());
    use Class::*;
    let x = 0x40_0000;
    let (bell, arrived) = (
        tt_isa::dm::credit_word(crate::mesh::BELL),
        tt_isa::dm::credit_word(crate::mesh::ARRIVED),
    );
    let (cx, cy) = (coords(2)[0].0 as u32, coords(2)[0].1 as u32);
    let exchange = vec![
        [op::CREDIT, cx, cy, bell, 1, 0, 0, 0],
        [op::WAIT_CREDIT, arrived, 1, 0, 0, 0, 0, 0],
        [op::CREDIT, cx, cy, arrived, 1u32.wrapping_neg(), 0, 0, 0],
    ];
    // A product on unit 1, the exchange on unit 0, a reader on unit 1.
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(exchange.clone()), None],
                vec![None, Some(vec![read(x + 0x1000)])],
            ]
        ),
        [Full, Full]
    );
    probe_mesh_words_local(true);
    let pruned = classes(
        2,
        &[
            vec![None, Some(vec![write(x)])],
            vec![Some(exchange.clone()), None],
            vec![None, Some(vec![read(x + 0x1000)])],
        ],
    );
    // As the mesh submits it: the exchange declares what it sends (`x`, which the product
    // wrote) and receives (`x + 0x1000`, which the reader reads). With its words analysed as
    // unit 0's own L1, the declaration alone keeps both barriers; with neither, both go.
    let declared = || {
        let mut c = capture(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(exchange.clone()), None],
                vec![None, Some(vec![read(x + 0x1000)])],
            ],
        );
        c.ops[1].desc = std::sync::Arc::new(
            crate::graph::OpDesc {
                reads: vec![crate::graph::Declared::test(1, vec![(0, u64::from(x), 64)])],
                writes: vec![crate::graph::Declared::test(
                    2,
                    vec![(0, u64::from(x) + 0x1000, 64)],
                )],
                ..crate::graph::OpDesc::test()
            }
            .moved_by("E1"),
        );
        analyse(&c, &coords(2), &BTreeSet::new()).classes
    };
    let by_declaration = declared();
    probe_ignore_declared(true);
    let by_neither = declared();
    probe_ignore_declared(false);
    probe_mesh_words_local(false);
    assert_eq!(pruned, [Unneeded, Unneeded], "the control");
    assert_eq!(by_declaration, [Full, Full], "the declaration alone");
    assert_eq!(by_neither, [Unneeded, Unneeded], "neither rule");
}

/// An op that declares a tensor none of its moves reaches orders against every unit, both
/// ways; one whose moves reach what it declares is analysed by its moves alone, and a tensor a
/// residency plan moved into L1 is not checked.
#[test]
fn a_declared_tensor_no_move_reaches_orders_against_everything() {
    let _probes = probes_read();
    use Class::*;
    let x = 0x40_0000u32;
    let t =
        |serial: u64, at: u32| crate::graph::Declared::test(serial, vec![(0, u64::from(at), 64)]);
    let with = |reads: Vec<crate::graph::Declared>, op1: Vec<[u32; 8]>| {
        let mut c = capture(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(op1), None],
                vec![None, Some(vec![read(x + 0x2000)])],
            ],
        );
        c.ops[1].desc = std::sync::Arc::new(crate::graph::OpDesc {
            reads,
            ..crate::graph::OpDesc::test()
        });
        c
    };
    // Op 1 declares `x` and moves nothing: both barriers kept.
    let c = with(vec![t(1, x)], vec![local()]);
    let a = analyse(&c, &coords(2), &BTreeSet::new());
    assert_eq!(a.classes, [Full, Full]);
    assert_eq!(a.unseen.len(), 1);
    // ... unless the plan moved `x` into L1.
    let skip = BTreeSet::from([crate::graph::TensorId::of(
        &crate::tensor::Slots::with_serial(1),
    )]);
    let a = analyse(&c, &coords(2), &skip);
    assert_eq!(a.classes, [Unneeded, Unneeded]);
    assert!(a.unseen.is_empty());
    // Op 1 reads `x`, as it declares: the read orders it after op 0, nothing orders op 2.
    let a = analyse(
        &with(vec![t(1, x)], vec![read(x)]),
        &coords(2),
        &BTreeSet::new(),
    );
    assert_eq!(a.classes, [Full, Unneeded]);
    assert!(a.unseen.is_empty());
    // A declaration with no extents (an identity alone) is not checked.
    let id = crate::graph::Declared::test(1, Vec::new());
    let a = analyse(&with(vec![id], vec![local()]), &coords(2), &BTreeSet::new());
    assert_eq!(a.classes, [Unneeded, Unneeded]);
}

#[test]
fn a_dependency_of_each_kind_keeps_its_barrier() {
    let _probes = probes_read();
    use Class::*;
    let x = 0x40_0000;
    // Read after write, on another unit, and on the same.
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(vec![read(x)]), None]
            ]
        ),
        [Full]
    );
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![None, Some(vec![read(x)])]
            ]
        ),
        [Unneeded]
    );
    // Write after read, and after write.
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![read(x)])],
                vec![Some(vec![write(x)]), None]
            ]
        ),
        [Full]
    );
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(vec![write(x)]), None]
            ]
        ),
        [Full]
    );
    // Reads after reads, and accesses that do not overlap, need nothing.
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![read(x)])],
                vec![Some(vec![read(x)]), None]
            ]
        ),
        [Unneeded]
    );
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(vec![read(x + 64)]), None]
            ]
        ),
        [Unneeded]
    );
    // Another tile's L1: a unicast and a multicast write, read by the tile itself.
    let c = coords(3);
    let wl1 = [
        op::WRITE_L1,
        c[0].0 as u32,
        c[0].1 as u32,
        0x8000,
        0x1000,
        64,
        0,
        0,
    ];
    let rl1 = [
        op::READ_L1,
        c[0].0 as u32,
        c[0].1 as u32,
        0x8000,
        0x2000,
        64,
        0,
        0,
    ];
    let corners = tt_isa::dm::mcast_corners(c[0], c[1]);
    let mcast = [op::WRITE_L1_MCAST, corners, 0, 0x8000, 0x1000, 64, 0, 0];
    assert_eq!(
        classes(
            3,
            &[
                vec![None, None, Some(vec![wl1])],
                vec![Some(vec![rl1]), None, None]
            ]
        ),
        [Full]
    );
    assert_eq!(
        classes(
            3,
            &[
                vec![None, None, Some(vec![mcast])],
                vec![Some(vec![rl1]), None, None]
            ]
        ),
        [Full]
    );
    // The multicast's rectangle stops at unit 1: unit 2's L1 is not written.
    let rl1_2 = [
        op::READ_L1,
        c[2].0 as u32,
        c[2].1 as u32,
        0x8000,
        0x2000,
        64,
        0,
        0,
    ];
    let mut w2 = vec![None, None, None];
    w2[2] = Some(vec![rl1_2]);
    assert_eq!(
        classes(3, &[vec![Some(vec![mcast]), None, None], w2]),
        [Unneeded]
    );
    // Two units' multicasts into different tiles: ordered where their trees share a router
    // (NoC #1 goes to lower columns, so 3 to 1 and 4 to 2 meet at 2 and 3), not where they
    // share none.
    let cast = |to: u8| {
        let corners = tt_isa::dm::mcast_corners((to, 2), (to, 2));
        Some(vec![[
            op::WRITE_L1_MCAST,
            corners,
            0,
            0x8000,
            0x1000,
            64,
            0,
            0,
        ]])
    };
    let none = || vec![None; 6];
    let [mut first, mut meets, mut apart] = [none(), none(), none()];
    first[2] = cast(1);
    meets[3] = cast(2);
    apart[5] = cast(5);
    assert_eq!(classes(6, &[first.clone(), meets]), [Full]);
    assert_eq!(classes(6, &[first, apart]), [Unneeded]);
    // Whatever the analysis cannot place depends on everything.
    let host = [op::HOST_READ, 0, 0, 0, 0x1000, 64, 0, 0];
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![local()])],
                vec![Some(vec![host]), None]
            ]
        ),
        [Full]
    );
}

#[test]
fn an_op_s_units_find_their_dependencies_before_any_records_its_own() {
    let _probes = probes_read();
    use Class::*;
    let x = 0x40_0000;
    // Unit 2 writes in op 0; in op 1 unit 1 writes the same bytes and unit 0 reads them: unit
    // 0 follows unit 2's op 0, not unit 1's share of its own op.
    let a = analyse(
        &capture(
            3,
            &[
                vec![None, None, Some(vec![write(x)])],
                vec![Some(vec![read(x)]), Some(vec![write(x)]), None],
            ],
        ),
        &coords(3),
        &BTreeSet::new(),
    );
    assert_eq!(a.deps_of(1)[&0], BTreeMap::from([(2, 0)]));
    assert_eq!(a.classes, [Full]);
    // Some of the units since: sparse.
    assert_eq!(
        classes(
            3,
            &[
                vec![None, Some(vec![write(x)]), Some(vec![write(x + 64)])],
                vec![Some(vec![read(x)]), None, None]
            ]
        ),
        [Sparse]
    );
    // A run: op 2 depends on op 0 across the unneeded barrier after op 0, so the barrier
    // after op 1 is kept.
    assert_eq!(
        classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(vec![local()]), None],
                vec![Some(vec![read(x)]), None],
            ]
        ),
        [Unneeded, Full]
    );
}

#[test]
fn an_indexed_record_s_extent_is_every_row_s() {
    let _probes = probes_read();
    // Tables over 1 to 8 channels, 4 to 13 tile columns, views from tile 0 and 7, of 1 to
    // 9,000 rows (past twice `EDGE_TILE_ROWS` tile rows, where only the ends are taken); a
    // select and a scatter of columns 1..4: the extents found equal every row's.
    let channels = [0u8, 2, 5, 1, 7, 3, 6, 4];
    for n in [1u8, 2, 3, 5, 8] {
        for ct in [4u32, 5, 8, 13] {
            for rows in [1u32, 31, 1000, 1023, 1025, 9000] {
                for first in [0u32, 7] {
                    let table = record::TensorRef {
                        n,
                        channels,
                        base: [
                            0x10_0000, 0x20_0000, 0x30_0000, 0x8000, 0x4_0000, 0, 64, 0x9_0000,
                        ],
                        first,
                        ct,
                        col_tiles: 0,
                        slot: 0,
                    }
                    .encode();
                    for (head, flags) in [
                        (record::SELECT_ROWS, 0),
                        (record::SELECT_ROWS, record::SELECT_ROWS_DENSE),
                        (record::SCATTER_ROWS, 0),
                        (record::SCATTER_ROWS, record::scatter_rows_dense(1)),
                        (record::SCATTER_ROWS, record::scatter_rows_dense(4)),
                    ] {
                        let rec = [
                            [head, 0x2_0000, 3, rows, 1, 3, 0x3_0000, flags],
                            table[0],
                            table[1],
                        ];
                        let mut every: BTreeMap<u8, (u64, u64)> = BTreeMap::new();
                        for v in 0..rows {
                            let mut emit = |w: [u32; 8]| {
                                let (lo, hi) = (u64::from(w[3]), u64::from(w[3] + w[5]));
                                let e = every.entry(w[1] as u8).or_insert((lo, hi));
                                *e = (e.0.min(lo), e.1.max(hi));
                                Ok(())
                            };
                            let r = match head {
                                record::SELECT_ROWS => record::expand_reads(&rec, |_| v, &mut emit),
                                _ => record::expand_writes(&rec, |_| v, &mut emit),
                            };
                            r.unwrap();
                        }
                        let mut out = Vec::new();
                        indexed(&rec, Placed::Span, &mut out);
                        let sampled: BTreeMap<u8, (u64, u64)> = out
                            .iter()
                            .map(|a| match *a {
                                Access::Range {
                                    space: Space::Gddr(c),
                                    lo,
                                    hi,
                                    write,
                                } => {
                                    assert_eq!(write, head == record::SCATTER_ROWS);
                                    (c, (lo, hi))
                                }
                                other => panic!("{other:?}"),
                            })
                            .collect();
                        assert_eq!(
                            sampled, every,
                            "{head:#x} {flags}, {n} channels, {ct} columns, {rows} rows, from tile \
                             {first}"
                        );
                    }
                }
            }
        }
    }
}

/// The cheaper analysis is the reference one, field by field, over random
/// captures of every size and the sweep's shapes. Watched failing (2026-12-08) by each of: an
/// unplaced move's floor naming the wrong unit, a class that ignores the floor, and an extent
/// search that counts a move starting at an extent's end as reaching it.
#[test]
fn the_analysis_is_the_reference_field_by_field() {
    let _probes = probes_read();
    for seed in 0..400u64 {
        let n = 2 + (seed % 9) as usize;
        let ops = 1 + (seed * 7 % 60) as usize;
        same_as_reference(&random_capture(seed, n, ops), n, &format!("seed {seed}"));
    }
    // The sweep's chain, a barrier needed every third op, an unplaced move early.
    let units = 24;
    let ops: Vec<Vec<Option<Vec<[u32; 8]>>>> = (0..90)
        .map(|k| {
            (0..units)
                .map(|u| {
                    let from = if k % 3 == 2 { (u + 1) % units } else { u };
                    let act =
                        |k: usize, u: usize| 0x1000_0000 + (((k % 2) * units + u) * 64) as u32;
                    let mut e = vec![
                        read(((k * units + u) * 64) as u32),
                        read(act(k, from)),
                        write(act(k + 1, u)),
                    ];
                    if k == 2 && u == 5 {
                        e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
                    }
                    Some(e)
                })
                .collect()
        })
        .collect();
    same_as_reference(&capture(units, &ops), units, "the sweep's chain");
}

/// Multi-unit `Access::Unknown` soundness regression: when op `k` has `Access::Unknown` on
/// multiple units (directly or via `unseen_tensors`) and op `k + 1` runs only on the last of
/// those units with no tracked GDDR overlap, the barrier after op `k` must NOT be classified
/// `Unneeded` (and an op on a third unit must depend on every unknown unit of op `k`).
#[test]
fn multi_unit_unknown_keeps_barrier_for_every_unit() {
    let _probes = probes_read();
    use Class::*;
    let unknown = [0xEE, 0, 0, 0, 0, 0, 0, 0];

    // Case 1: op 0 has `Access::Unknown` on units 0 and 1; op 1 runs only on unit 1.
    let c1 = capture(
        2,
        &[
            vec![Some(vec![unknown]), Some(vec![unknown])],
            vec![None, Some(vec![local()])],
        ],
    );
    let a1 = analyse(&c1, &coords(2), &BTreeSet::new());
    assert_eq!(a1.classes, [Full]);
    assert_eq!(a1.deps_of(1)[&1], BTreeMap::from([(0, 0)]));
    same_as_reference(&c1, 2, "multi-unit unknown at op 0");

    // Case 2: op 1 (after a kept barrier, so `start == 1`) has `Access::Unknown` on units 0
    // and 1; op 2 runs only on unit 1 with no range overlap.
    let c2 = capture(
        3,
        &[
            vec![None, None, Some(vec![write(0x4000)])],
            vec![Some(vec![unknown]), Some(vec![unknown]), None],
            vec![None, Some(vec![local()]), None],
        ],
    );
    let a2 = analyse(&c2, &coords(3), &BTreeSet::new());
    assert_eq!(a2.classes, [Full, Full]);
    assert_eq!(a2.deps_of(2)[&1], BTreeMap::from([(0, 1), (2, 0)]));
    same_as_reference(&c2, 3, "multi-unit unknown after kept barrier");

    // Case 3: `unseen_tensors` pushes `Access::Unknown` onto every unit of op 0; op 1 runs
    // only on unit 1.
    let mut c3 = capture(
        2,
        &[
            vec![Some(vec![local()]), Some(vec![local()])],
            vec![None, Some(vec![local()])],
        ],
    );
    c3.ops[0].desc = std::sync::Arc::new(crate::graph::OpDesc {
        reads: vec![crate::graph::Declared::test(1, vec![(0, 0x40_0000, 64)])],
        ..crate::graph::OpDesc::test()
    });
    let a3 = analyse(&c3, &coords(2), &BTreeSet::new());
    assert_eq!(a3.unseen.len(), 1);
    assert_eq!(a3.classes, [Full]);
    assert_eq!(a3.deps_of(1)[&1], BTreeMap::from([(0, 0)]));
    same_as_reference(&c3, 2, "multi-unit unseen tensor");

    // Case 4: op 1 on unit 2 must depend on both unit 0 and unit 1 from op 0 (`Full`, not
    // `Sparse`).
    let c4 = capture(
        3,
        &[
            vec![Some(vec![unknown]), Some(vec![unknown]), None],
            vec![None, None, Some(vec![local()])],
        ],
    );
    let a4 = analyse(&c4, &coords(3), &BTreeSet::new());
    assert_eq!(a4.classes, [Full]);
    assert_eq!(a4.deps_of(1)[&2], BTreeMap::from([(0, 0), (1, 0)]));
    same_as_reference(&c4, 3, "multi-unit unknown seen by third unit");
}

/// A fragmented multi-op GDDR workload (varying-offset activation writes, broad channel-wide
/// indexed-style reads across > 5 units, untracked weight reads, and occasional multi-unit
/// `Access::Unknown`) matches `reference::analyse` field by field.
#[test]
fn fragmented_gddr_matches_reference() {
    let _probes = probes_read();
    let n = 12usize;
    let ops_n = 80usize;
    let mut x = 0x517c_c1b7_2722_0a95u64;
    let mut next = move |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m.max(1)
    };
    let gddr = |op: u32, ch: u64, at: u64, len: u64| {
        [op, ch as u32, 0, at as u32, 0x1000, len as u32, 0, 0]
    };
    let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::with_capacity(ops_n);
    for k in 0..ops_n {
        let mut per = Vec::with_capacity(n);
        for u in 0..n {
            let mut e = Vec::new();
            // Untracked weight read in a high address range never written.
            e.push(gddr(
                op::READ,
                u as u64 % 8,
                0x2000_0000 + (k * n + u) as u64 * 64,
                64,
            ));
            if k % 11 == 5 {
                // Broad channel-wide read (indexed-style) across all units on channel 0..4.
                e.push(gddr(op::READ, u as u64 % 4, 0x10_0000, 0x10000));
            } else if k % 11 == 10 {
                // Broad overwrite collapsing fragmented spans.
                e.push(gddr(
                    op::WRITE,
                    u as u64 % 4,
                    0x10_0000 + (u as u64 / 4) * 0x4000,
                    0x4000,
                ));
            } else {
                // Fragmented varying-offset reads & writes inside 0x10_0000..0x11_0000.
                let ch = next(4);
                let w_off = 0x10_0000 + next(240) * 256;
                let w_len = (1 + next(8)) * 256;
                let r_off = 0x10_0000 + next(240) * 256;
                let r_len = (1 + next(8)) * 256;
                e.push(gddr(op::READ, ch, r_off, r_len));
                e.push(gddr(op::WRITE, ch, w_off, w_len));
            }
            if k == 23 && (u == 2 || u == 7) {
                e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
            }
            per.push(Some(e));
        }
        plan.push(per);
    }
    same_as_reference(&capture(n, &plan), n, "fragmented GDDR workload");
}

/// Stress benchmark on a fragmented multi-op GDDR capture (120 units, 8 channels, varying
/// write offsets + periodic broad channel-wide indexed reads + untracked weight reads),
/// comparing `analyse` against `reference::analyse` on a 250-op slice and sweeping up to 2000
/// ops. Run in release:
/// `cargo test -p tt-kernels --release --lib barrier_analysis_fragmented_gddr_benchmark -- --ignored --nocapture`
#[test]
#[ignore = "a timing sweep, not a gate"]
fn barrier_analysis_fragmented_gddr_benchmark() {
    use crate::startup::Stage;
    const UNITS: usize = 120;
    let build = |ops_n: usize| -> Capture {
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut next = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m.max(1)
        };
        let gddr = |op: u32, ch: u64, at: u64, len: u64| {
            [op, ch as u32, 0, at as u32, 0x1000, len as u32, 0, 0]
        };
        let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::with_capacity(ops_n);
        for k in 0..ops_n {
            let mut per = Vec::with_capacity(UNITS);
            for u in 0..UNITS {
                let ch = (u % 8) as u64;
                let mut e = Vec::with_capacity(4);
                // Untracked weight read.
                e.push(gddr(
                    op::READ,
                    ch,
                    0x4000_0000 + ((k * UNITS + u) as u64) * 2048,
                    2048,
                ));
                if k % 10 == 9 {
                    // Broad indexed-style read spanning the entire activation arena on `ch`.
                    e.push(gddr(op::READ, ch, 0x0100_0000, 0x0020_0000));
                } else if k % 10 == 4 {
                    // Large contiguous write reusing a slice of the arena.
                    let slice = (u / 8) as u64;
                    e.push(gddr(
                        op::WRITE,
                        ch,
                        0x0100_0000 + slice * 0x0002_0000,
                        0x0002_0000,
                    ));
                } else {
                    // Fragmented reads and writes at varying offsets across the 2 MiB arena.
                    let w_off = 0x0100_0000 + next(8192) * 256;
                    let w_len = (1 + next(8)) * 256;
                    let r_off = 0x0100_0000 + next(8192) * 256;
                    let r_len = (1 + next(8)) * 256;
                    e.push(gddr(op::READ, ch, r_off, r_len));
                    e.push(gddr(op::WRITE, ch, w_off, w_len));
                }
                per.push(Some(e));
            }
            plan.push(per);
        }
        capture(UNITS, &plan)
    };
    let stages = [
        Stage::Footprints,
        Stage::Segments,
        Stage::Dependencies,
        Stage::Classes,
        Stage::Unread,
    ];
    let thread = std::thread::current().name().unwrap_or("").to_string();
    let stage_time = |stage| {
        crate::startup::report()
            .get(&thread, stage)
            .map_or(0.0, |t| t.inclusive.as_secs_f64())
    };
    let at = coords(UNITS);
    let c_cmp = build(250);
    let t_ref = std::time::Instant::now();
    let r = reference::analyse(&c_cmp, &at, &BTreeSet::new());
    let ref_s = t_ref.elapsed().as_secs_f64();
    let t_opt = std::time::Instant::now();
    let a = analyse(&c_cmp, &at, &BTreeSet::new());
    let opt_s = t_opt.elapsed().as_secs_f64();
    assert_eq!(a.classes, r.classes);
    for (k, deps) in r.deps.iter().enumerate() {
        assert_eq!(&a.deps_of(k), deps);
    }
    println!(
        "250-op fragmented GDDR (120 units): reference={ref_s:.3}s, analyse={opt_s:.3}s ({:.1}x speedup)",
        ref_s / opt_s.max(1e-9)
    );
    println!(
        "| ops | footprints s | segments s | dependencies s | classes s | unread s | total s |"
    );
    println!("|--:|--:|--:|--:|--:|--:|--:|");
    for ops_n in [500usize, 1000, 2000] {
        let c = build(ops_n);
        let before: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
        let t0 = std::time::Instant::now();
        let _ = analyse(&c, &at, &BTreeSet::new());
        let total = t0.elapsed().as_secs_f64();
        let after: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
        let cols: Vec<String> = after
            .iter()
            .zip(&before)
            .map(|(a, b)| format!("{:.3}", a - b))
            .collect();
        println!("| {ops_n} | {} | {total:.3} |", cols.join(" | "));
    }
}

/// How barrier analysis and pruning grow with a capture's ops, by stage
/// (`docs/guide/traced-execution.md`): host-only, so the growth of each loop is read without
/// a card. A chain of ops on 120 units, each unit reading a weight of its own and the
/// activation its own unit wrote, and every eighth op the next unit's (a barrier kept), or
/// never (one run pruned whole); each also with one move that cannot be placed early on. `TT_SWEEP_OPS=500,1000,2000` sets the
/// lengths. Run in release:
/// `cargo test -p tt-kernels --release --lib barrier_analysis_by_capture_length -- --ignored --nocapture`.
#[test]
#[ignore = "a timing sweep, not a gate"]
fn barrier_analysis_by_capture_length() {
    use crate::startup::Stage;
    const UNITS: usize = 120;
    let lengths: Vec<usize> = std::env::var("TT_SWEEP_OPS")
        .ok()
        .map(|v| v.split(',').map(|n| n.trim().parse().unwrap()).collect())
        .unwrap_or_else(|| vec![500, 1000, 2000, 4000]);
    let stages = [
        Stage::Footprints,
        Stage::Segments,
        Stage::Dependencies,
        Stage::Classes,
        Stage::Unread,
    ];
    let thread = std::thread::current().name().unwrap_or("").to_string();
    let stage_time = |stage| {
        crate::startup::report()
            .get(&thread, stage)
            .map_or(0.0, |t| t.inclusive.as_secs_f64())
    };
    println!(
        "| every | unknown | ops | footprints s | segments s | dependencies s | classes s | unread s | prune s | kept |"
    );
    println!("|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|");
    // A barrier the data needs every `every` ops (0: none, one run pruned whole).
    for (every, unknown) in [(8, false), (8, true), (0, false), (0, true)] {
        for &n in &lengths {
            let act = |k: usize, u: usize| 0x1000_0000 + (((k % 2) * UNITS + u) * 64) as u32;
            let ops: Vec<Vec<Option<Vec<[u32; 8]>>>> = (0..n)
                .map(|k| {
                    (0..UNITS)
                        .map(|u| {
                            let from = if every > 0 && k % every == every - 1 {
                                (u + 1) % UNITS
                            } else {
                                u
                            };
                            // Over eight channels, as a session's tensors are.
                            let on = |mut e: [u32; 8], ch: usize| {
                                e[1] = (ch % 8) as u32;
                                e
                            };
                            let mut e = vec![
                                on(read(((k * UNITS + u) * 64) as u32), u),
                                on(read(act(k, from)), from),
                                on(write(act(k + 1, u)), u),
                            ];
                            if unknown && k == 2 && u == 0 {
                                e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            Some(e)
                        })
                        .collect()
                })
                .collect();
            let mut c = capture(UNITS, &ops);
            let before: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
            let a = analyse(&c, &coords(UNITS), &BTreeSet::new());
            let after: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
            let at = std::time::Instant::now();
            let keep = keep_from(&a);
            let kept = keep.iter().filter(|&&k| k).count();
            prune(&mut c, &keep).unwrap();
            let pruned = at.elapsed().as_secs_f64();
            let t: Vec<String> = after
                .iter()
                .zip(&before)
                .map(|(a, b)| format!("{:.3}", a - b))
                .collect();
            println!(
                "| {every} | {unknown} | {n} | {} | {pruned:.3} | {kept} |",
                t.join(" | ")
            );
        }
    }
}
