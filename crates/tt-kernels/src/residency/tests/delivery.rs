//! Rectangles, holders and the moves an applied plan rewrites.

use super::*;

use super::super::from_capture::walk;
use tt_isa::dm::{op, record};

#[test]
fn rectangles_cover_exactly_the_tiles() {
    assert_eq!(rectangles(&[(1, 2)]), [((1, 2), (1, 2))]);
    // Two full rows of 1..=3: one rectangle; a gap at column 8 splits a row.
    let two_rows: Vec<(u8, u8)> = (2..=3).flat_map(|y| (1..=3).map(move |x| (x, y))).collect();
    assert_eq!(rectangles(&two_rows), [((1, 2), (3, 3))]);
    assert_eq!(
        rectangles(&[(7, 2), (10, 2)]),
        [((7, 2), (7, 2)), ((10, 2), (10, 2))]
    );
    // A ragged last row: the full rows, then the rest.
    let mut ragged = two_rows.clone();
    ragged.push((1, 4));
    let r = rectangles(&ragged);
    let covered: BTreeSet<(u8, u8)> = r
        .iter()
        .flat_map(|&(s, e)| (s.1..=e.1).flat_map(move |y| (s.0..=e.0).map(move |x| (x, y))))
        .collect();
    assert_eq!(covered, ragged.iter().copied().collect());
    assert_eq!(
        covered.len(),
        r.iter()
            .map(|&(s, e)| (e.0 - s.0 + 1) as usize * (e.1 - s.1 + 1) as usize)
            .sum()
    );
}

/// `h` holders split the readers into contiguous runs, each held by its middle reader; every
/// reader has a holder among them; `h` past the readers is every reader; the same readers
/// give the same holders.
#[test]
fn holders_split_the_readers_evenly() {
    let readers: Vec<usize> = (0..104).collect();
    let (held, of) = holders(&readers, 4);
    assert_eq!(held, [13, 39, 65, 91]);
    assert_eq!(of.len(), readers.len());
    assert!(of.values().all(|h| held.contains(h)));
    assert_eq!((of[&0], of[&25], of[&26], of[&103]), (13, 13, 39, 91));
    let per: Vec<usize> = held
        .iter()
        .map(|h| of.values().filter(|&v| v == h).count())
        .collect();
    assert_eq!(per, [26, 26, 26, 26]);
    // Not contiguous unit indices: the readers' own, in order.
    let (held, of) = holders(&[3, 5, 8, 40], 2);
    assert_eq!(held, [5, 40]);
    assert_eq!((of[&3], of[&8]), (5, 40));
    let (held, _) = holders(&[3, 5], 8);
    assert_eq!(held, [3, 5], "more holders than readers: every reader");
    assert_eq!(holders(&readers, 1).0, [52]);
    assert_eq!(holders(&readers, 4), holders(&readers, 4));
}

/// A packed twin (2 tiles, tensor 0) written by units 0-3 a tile each and read whole by units
/// 0-7, its rewrite applied with `rows`: the `Applied`, the twin and the `Index` of its GDDR.
fn twin_applied(rows: Rows) -> (Applied, crate::tensor::DramTensor, Index) {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
    let index = Index::new(alloc.logged());
    let writes: Vec<Access> = (0..4)
        .map(|u| (0, u, true, if u < 2 { &[0u32][..] } else { &[1u32][..] }))
        .collect();
    let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
    let g = graph(&[2], &[("mul", &writes), ("matmul", &reads)]);
    let plan = Plan::make_rows(&g, 96 << 10, rows, |_, _| true);
    plan.check(&g).unwrap();
    let coords = [1u8, 2, 3, 4, 5, 6, 7, 10].map(|x| (x, 2)).to_vec();
    let base = tt_isa::l1::DATA.end - (96 << 10);
    let applied = Applied::new(g, plan, vec![0, 0], base, coords).expect("the twin resident");
    (applied, twin, index)
}

/// The reads of the whole twin into slots from `at`: the packed `A` read a product queues.
fn twin_reads(twin: &crate::tensor::DramTensor, at: u32) -> Vec<[u32; 8]> {
    let mut e = vec![[record::READ_RUN, 0, 2, at, 0, 1, 0, 0]];
    e.extend(twin.tensor_ref().encode());
    e
}

/// `Rows::Held`: a twin read whole by eight units is held by two of them; each producer's
/// face-row writes become one `WRITE_L1` to each holder and no multicast; each reader's two
/// tile reads become one `READ_L1` of its holder's region.
#[test]
fn a_held_row_is_written_to_its_holders_and_read_from_them() {
    let (a, twin, index) = twin_applied(Rows::Held(2));
    let held = &a.plan.held[&0];
    assert_eq!(held.holders, [2, 6]);
    let at = |u: usize| a.address(0, u, 0).unwrap();
    assert_eq!(at(2), at(6), "every holder holds the row at one address");
    assert!(
        a.address(0, 1, 0).is_none(),
        "a reader that is no holder holds nothing"
    );
    // Unit 1 writes output tiles 16..32: twin tile 0's rows 16-31, two face rows each.
    let writes = crate::tensor::packed_twin_writes(&twin, 16, 16, 0x4_0000);
    let out = a.rewrite(&index, 0, 1, &writes).unwrap();
    assert_eq!(out.len(), 2 * writes.len());
    assert!(out.iter().all(|e| e[0] == op::WRITE_L1));
    for (w, pair) in writes.iter().zip(out.chunks(2)) {
        let (_, tile, byte) = index.locate(w[1], w[3]).unwrap();
        assert_eq!(tile, 0);
        for (e, v) in pair.iter().zip([2usize, 6]) {
            let (x, y) = a.coords[v];
            assert_eq!(
                *e,
                [
                    op::WRITE_L1,
                    x as u32,
                    y as u32,
                    (at(v) + byte) as u32,
                    w[4],
                    64,
                    0,
                    0
                ]
            );
        }
    }
    // Each reader reads both tiles from its holder, as one request.
    for (u, holder) in [(0, 2), (3, 2), (4, 6), (7, 6), (6, 6)] {
        let out = a
            .rewrite(&index, 1, u, &twin_reads(&twin, 0x5_0000))
            .unwrap();
        let (x, y) = a.coords[holder];
        assert_eq!(
            out,
            [[
                op::READ_L1,
                x as u32,
                y as u32,
                at(holder) as u32,
                0x5_0000,
                2 * SLOT as u32,
                0,
                0
            ]],
            "unit {u}"
        );
    }
}

/// Two rows (a tile each), each read by six units of its own: held on two of each row's readers,
/// each piece written to its row's holders alone and each reader served by one of its own row's.
/// A reader of both rows is a group of its own. Written a tile a move, nothing is held; nor where
/// more groups read a tile than it is worth writing to.
#[test]
fn each_group_s_row_is_held_by_its_own_readers() {
    const ROWS: [&[u32]; 2] = [&[0], &[1]];
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
    let index = Index::new(alloc.logged());
    let of_two_rows = |pieces: usize, more: &[&'static [u32]]| {
        let writes: Vec<Access> = (0..2 * pieces)
            .map(|u| (0, u, true, ROWS[u / pieces]))
            .collect();
        let mut reads: Vec<Access> = (0..12).map(|u| (0, u, false, ROWS[u / 6])).collect();
        reads.extend(
            more.iter()
                .zip(12..)
                .map(|(&tiles, u)| (0, u, false, tiles)),
        );
        let g = graph(&[6], &[("pack_row", &writes), ("matmul", &reads)]);
        let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
        plan.check(&g).unwrap();
        assert!(matches!(plan.place[0], Place::Resident { .. }));
        (g, plan)
    };
    let (g, plan) = of_two_rows(2, &[]);
    let held = &plan.held[&0];
    assert_eq!(held.holders, [1, 4, 7, 10]);
    let of: Vec<usize> = held.of.values().copied().collect();
    assert_eq!(of, [1, 1, 1, 4, 4, 4, 7, 7, 7, 10, 10, 10]);
    // A reader served by the other row's holder is refused.
    let mut bad = plan.clone();
    bad.held.get_mut(&0).unwrap().of.insert(0, 7);
    assert_eq!(bad.check(&g), Err(Hazard::NotHeld { tensor: 0 }));

    let coords: Vec<(u8, u8)> = (1..13).map(|x| (x, 2)).collect();
    let base = tt_isa::l1::DATA.end - (96 << 10);
    let a = Applied::new(g, plan, vec![0, 0], base, coords).unwrap();
    for (row, holders) in [(0, [1, 4]), (1, [7, 10])] {
        // Output tiles `32 row..` of the pack: this row's pieces.
        let writes = crate::tensor::packed_twin_writes(&twin, 32 * row, 16, 0x4_0000);
        let out = a.rewrite(&index, 0, 2 * row, &writes).unwrap();
        assert_eq!(out.len(), 2 * writes.len());
        for (w, pair) in writes.iter().zip(out.chunks(2)) {
            let (_, tile, byte) = index.locate(w[1], w[3]).unwrap();
            assert_eq!(tile as usize, row);
            for (e, v) in pair.iter().zip(holders) {
                let to = (a.address(0, v, tile).unwrap() + byte) as u32;
                let x = a.coords[v].0 as u32;
                assert_eq!(*e, [op::WRITE_L1, x, 2, to, w[4], 64, 0, 0]);
            }
        }
    }

    let (_, both) = of_two_rows(2, &[&[0, 1]]);
    assert_eq!(both.held[&0].holders, [1, 4, 7, 10, 12]);
    assert_eq!(both.held[&0].of[&12], 12);
    assert!(of_two_rows(1, &[]).1.held.is_empty());
    let many: [&[u32]; 4] = [&[0, 2], &[0, 3], &[0, 4], &[0, 5]];
    assert!(of_two_rows(2, &many).1.held.is_empty());
}

/// Phase 3: a product's output (`[1, 4]` tiles, tensor 0) written by `SCATTER`s, units 0 and 1
/// two columns each, and read by the next op sharded: tile 0 by its writer, tile 1 by unit 2,
/// tile 2 by unit 3, tile 3 by units 4 and 5 (a RoPE partner). Each expanded write is plain
/// and becomes a `WRITE_L1` to each reader, by unicast even where two readers are neighbours;
/// each reader reads its tile from its own region.
#[test]
fn a_scatter_writes_into_its_readers_l1() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    let c = crate::tensor::DramTensor::alloc(&mut alloc, 32, 128).unwrap();
    let index = Index::new(alloc.logged());
    let scatter = |j0: u32| {
        let mut e = vec![[record::SCATTER, 0x4_0010, SLOT as u32, 0, 1, j0, 2, 0]];
        e.extend(c.tensor_ref().encode());
        e
    };
    let mut whole = Vec::new();
    assert_eq!(walk(&scatter(0), &mut |w, p, _| whole.push((w[0], p))), 0);
    assert_eq!(
        whole,
        [(op::WRITE, true); 2],
        "a SCATTER's writes are plain"
    );
    let writes: Vec<Access> = vec![(0, 0, true, &[0, 1]), (0, 1, true, &[2, 3])];
    let reads: Vec<Access> = vec![
        (0, 0, false, &[0]),
        (0, 2, false, &[1]),
        (0, 3, false, &[2]),
        (0, 4, false, &[3]),
        (0, 5, false, &[3]),
    ];
    let g = graph(&[4], &[("matmul", &writes), ("add", &reads)]);
    let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(HOLDERS), |_, u| u.plain);
    plan.check(&g).unwrap();
    assert!(plan.held.is_empty(), "a sharded output is not held");
    let coords = [1u8, 2, 3, 4, 5, 6].map(|x| (x, 2)).to_vec();
    let base = tt_isa::l1::DATA.end - (96 << 10);
    let a = Applied::new(g, plan, vec![0, 0], base, coords).expect("the output resident");
    let at = |u: usize, tile: u32| a.address(0, u, tile).unwrap() as u32;
    let to = |u: usize, tile: u32, from: u32| {
        let (x, y) = a.coords[u];
        [
            op::WRITE_L1,
            x as u32,
            y as u32,
            at(u, tile) + 16,
            from,
            4096,
            0,
            0,
        ]
    };
    assert_eq!(
        a.rewrite(&index, 0, 0, &scatter(0)).unwrap(),
        [to(0, 0, 0x4_0010), to(2, 1, 0x4_0010 + SLOT as u32)]
    );
    assert_eq!(
        a.rewrite(&index, 0, 1, &scatter(2)).unwrap(),
        [
            to(3, 2, 0x4_0010),
            to(4, 3, 0x4_0010 + SLOT as u32),
            to(5, 3, 0x4_0010 + SLOT as u32)
        ]
    );
    // Unit 5 reads tile 3 (a `READ_RUN` of one tile) from its own region.
    let mut read = vec![[record::READ_RUN, 3, 1, 0x5_0000, 0, 4, 0, 0]];
    read.extend(c.tensor_ref().encode());
    let (x, y) = a.coords[5];
    assert_eq!(
        a.rewrite(&index, 1, 5, &read).unwrap(),
        [[
            op::READ_L1,
            x as u32,
            y as u32,
            at(5, 3),
            0x5_0000,
            SLOT as u32,
            0,
            0
        ]]
    );
}

/// `Rows::Multicast` keeps Phase 2's copies (a multicast a write), and `Rows::Gddr` keeps the
/// row in GDDR; a held plan whose reader reads from a unit that is not a holder is refused.
#[test]
fn rows_choose_the_delivery_and_a_misrouted_holder_is_refused() {
    let (a, twin, index) = twin_applied(Rows::Multicast);
    assert!(a.plan.held.is_empty());
    let writes = crate::tensor::packed_twin_writes(&twin, 0, 1, 0x4_0000);
    let out = a.rewrite(&index, 0, 0, &writes).unwrap();
    assert!(out.iter().any(|e| e[0] == op::WRITE_L1_MCAST), "{out:x?}");
    let held = twin_applied(Rows::Held(2)).0;
    let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
    let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..])];
    let g = graph(&[2], &[("mul", &writes), ("matmul", &reads)]);
    let p = Plan::make_rows(&g, 96 << 10, Rows::Gddr, |_, _| true);
    assert_eq!(p.place[0], Place::Gddr(Reason::NoPath));
    // The negative control: a reader pointed at a unit that holds nothing.
    let mut bad = held.plan.clone();
    bad.held.get_mut(&0).unwrap().of.insert(0, 1);
    assert_eq!(bad.check(&held.graph), Err(Hazard::NotHeld { tensor: 0 }));
    let mut bad = held.plan.clone();
    bad.held.get_mut(&0).unwrap().of.remove(&5);
    assert_eq!(bad.check(&held.graph), Err(Hazard::NotHeld { tensor: 0 }));
    assert_eq!(held.plan.check(&held.graph), Ok(()));
}

/// A tensor the graph makes and never reads (tensor 1, beside a held twin) has its writes
/// dropped: they leave the list, the twin's are rewritten as before. A read of it is refused
/// by the rewrite, and a plan dropping a tensor that is read by the check.
#[test]
fn a_never_read_tensor_s_writes_are_dropped() {
    let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
    alloc.start_log();
    let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
    let tiles = crate::tensor::DramTensor::alloc(&mut alloc, 1, 64).unwrap();
    let index = Index::new(alloc.logged());
    let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..]), (1, 0, true, &[0u32, 1][..])];
    let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
    let g = graph(&[2, 2], &[("mul", &writes), ("matmul", &reads)]);
    let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
    assert_eq!(plan.place[1], Place::Gddr(Reason::NeverRead));
    assert_eq!(plan.dropped, BTreeSet::from([1]));
    plan.check(&g).unwrap();
    let coords = [1u8, 2, 3, 4, 5, 6, 7, 10].map(|x| (x, 2)).to_vec();
    let base = tt_isa::l1::DATA.end - (96 << 10);
    let a = Applied::new(g.clone(), plan.clone(), vec![0, 0], base, coords).unwrap();
    // The tile writes of tensor 1 (a `WRITE_RUN`) vanish; the twin's face rows do not.
    let mut list = vec![[record::WRITE_RUN, 0, 2, 0x4_0000, 0, 2, 0, 0]];
    list.extend(tiles.tensor_ref().encode());
    assert_eq!(
        a.rewrite(&index, 0, 0, &list).unwrap(),
        Vec::<[u32; 8]>::new()
    );
    let twin_writes = crate::tensor::packed_twin_writes(&twin, 0, 2, 0x4_0000);
    let out = a.rewrite(&index, 0, 0, &twin_writes).unwrap();
    assert_eq!(out.len(), 2 * twin_writes.len(), "each to two holders");
    // A read of it: refused.
    let mut read = vec![[record::READ_RUN, 0, 2, 0x5_0000, 0, 2, 0, 0]];
    read.extend(tiles.tensor_ref().encode());
    let why = a.rewrite(&index, 1, 3, &read).unwrap_err();
    assert!(why.contains("dropped"), "{why}");
    // The negative control: the plan drops the twin, which is read.
    let mut bad = plan.clone();
    bad.dropped.insert(0);
    assert_eq!(bad.check(&g), Err(Hazard::ReadDropped { tensor: 0 }));
}

/// A row read whole by some units and in part by another is not read alike: no one holder's
/// copy is what each reads, so `Rows::Held` leaves it in GDDR.
#[test]
fn a_row_not_read_alike_is_not_held() {
    let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..])];
    let whole: Vec<Access> = (0..4).map(|u| (0, u, false, &[0u32, 1][..])).collect();
    let part: Vec<Access> = vec![(0, 5, false, &[1u32][..])];
    let g = graph(
        &[2],
        &[("mul", &writes), ("matmul", &whole), ("add", &part)],
    );
    assert!(g.tensors[0].replicated() && !g.tensors[0].read_alike());
    let p = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
    assert_eq!(p.place[0], Place::Gddr(Reason::NoPath));
    let p = Plan::make_rows(&g, 96 << 10, Rows::Multicast, |_, _| true);
    assert!(matches!(p.place[0], Place::Resident { .. }));
}

#[test]
fn layouts_are_read_off_the_units() {
    let one = |unit: usize, ts: &[u32]| (unit, ts.iter().copied().collect::<BTreeSet<u32>>());
    let u = |reads: Vec<(usize, BTreeSet<u32>)>| Use {
        reads: reads.into_iter().collect(),
        ..Use::default()
    };
    assert_eq!(
        u(vec![one(0, &[0, 1]), one(1, &[0, 1])]).layout(),
        Layout::Replicated
    );
    assert_eq!(
        u(vec![one(0, &[0]), one(1, &[1])]).layout(),
        Layout::Sharded
    );
    assert_eq!(
        u(vec![one(0, &[0, 1]), one(1, &[1, 2])]).layout(),
        Layout::Mixed
    );
    // Bytes a unit: the most any unit holds, over every reader.
    let t = Tensor {
        tiles: 2,
        slot_bytes: SLOT,
        internal: true,
        agent: false,
        uses: vec![u(vec![one(0, &[0]), one(1, &[1])]), u(vec![one(0, &[1])])],
    };
    assert_eq!(t.bytes_a_unit(), (2 * SLOT).div_ceil(ALIGN) * ALIGN);
}
