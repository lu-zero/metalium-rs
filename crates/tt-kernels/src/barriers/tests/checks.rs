//! What one op's units may not do to each other.

use super::*;

use std::collections::BTreeSet;

use super::super::access::{credit_owner_at, signals_agent};
use tt_isa::dm::{op, record};

/// Only a read of what another unit writes is found: not a unit's own, not a neighbouring
/// range, not the same address of another channel; and under a longer range that began before.
#[test]
fn a_read_of_what_another_unit_writes_is_found() {
    use crate::tensor::{Step, TransferBatch};
    let of = |head, ch, at, len| [head, ch, 0, at, 0x2_0000, len, 0, 0];
    let list = |entries| Step::List {
        what: "test",
        entries,
    };
    let units = [(1, 2), (2, 2)];
    let write = || list(vec![of(op::WRITE, 3, 0x1000, 0x1000)]);
    let read = |ch, at| Step::Transfer {
        what: "test",
        depth: 1,
        batches: vec![TransferBatch {
            read: vec![of(op::READ, 3, 0x800, 0x40), of(op::READ, ch, at, 0x40)],
            write: vec![],
        }],
    };
    let found = |a, b| read_before_written(&[a, b], &units);
    assert_eq!(found(vec![write(), read(3, 0x1fc0)], vec![]), None);
    assert_eq!(found(vec![write()], vec![read(3, 0x2000)]), None);
    assert_eq!(found(vec![write()], vec![read(4, 0x1000)]), None);
    assert_eq!(
        found(vec![write()], vec![read(3, 0x1fc0)]),
        Some((1, 0, 3, 0x1fc0))
    );
    let long = list(vec![of(op::READ, 3, 0, 0x4000)]);
    assert_eq!(found(vec![long], vec![write()]), Some((0, 1, 3, 0x1000)));
}

/// A write is held to what the op writes, a read to all it declares; a move over a tensor's
/// end, or of another channel, is outside it.
#[test]
fn a_move_outside_the_declared_tensors_is_found() {
    use crate::graph::{Declared, OpDesc};
    use crate::tensor::Step;
    let mut desc = OpDesc::new("test", [], []);
    desc.reads = vec![Declared::test(1, vec![(3, 0x1000, 0x1000)])];
    desc.writes = vec![Declared::test(2, vec![(3, 0x4000, 0x1000)])];
    let found = |desc: &OpDesc, head, ch, at, len| {
        let entries = vec![[head, ch, 0, at, 0x2_0000, len, 0, 0]];
        let list = Step::List {
            what: "test",
            entries,
        };
        undeclared_move(&[vec![list]], desc, &[(1, 2)])
    };
    assert_eq!(found(&desc, op::READ, 3, 0x1800, 0x800), None);
    assert_eq!(found(&desc, op::READ, 3, 0x4000, 0x40), None);
    assert_eq!(found(&desc, op::WRITE, 3, 0x4000, 0x1000), None);
    let outside = Some((false, 3, 0x1fc0, 0x2040));
    assert_eq!(found(&desc, op::READ, 3, 0x1fc0, 0x80), outside);
    let other = Some((false, 4, 0x1000, 0x1040));
    assert_eq!(found(&desc, op::READ, 4, 0x1000, 0x40), other);
    let into_operand = Some((true, 3, 0x1000, 0x1040));
    assert_eq!(found(&desc, op::WRITE, 3, 0x1000, 0x40), into_operand);
    // A row select of a 96-row table on two channels, whose indices the card reads: held to
    // each row it may read, not to the span between them.
    let table = record::TensorRef {
        n: 2,
        channels: [3, 5, 0, 0, 0, 0, 0, 0],
        base: [0x8000, 0x2_0000, 0, 0, 0, 0, 0, 0],
        first: 0,
        ct: 1,
        col_tiles: 0,
        slot: 0,
    }
    .encode();
    let select = |rows| {
        let head = [record::SELECT_ROWS, 0x2_0000, 1, rows, 0, 1, 0x3_0000, 0];
        let list = Step::List {
            what: "test",
            entries: vec![head, table[0], table[1]],
        };
        vec![vec![list]]
    };
    let slot = tt_isa::dm::TILE_SLOT;
    // Tiles 0 and 2 on channel 3, declared as two pieces: no one piece holds the span of both.
    let mut of = OpDesc::new("test", [], []);
    of.reads = vec![Declared::test(
        4,
        vec![
            (3, 0x8000, slot),
            (3, 0x8000 + slot, slot),
            (5, 0x2_0000, slot),
        ],
    )];
    assert_eq!(undeclared_move(&select(96), &of, &[(1, 2)]), None);
    of.reads[0].gddr.remove(1);
    let past = undeclared_move(&select(96), &of, &[(1, 2)]);
    assert!(matches!(past, Some((false, 3, lo, _)) if lo >= 0x8000 + slot));
    assert_eq!(undeclared_move(&select(64), &of, &[(1, 2)]), None);
    // One tensor known by its identity alone: nothing can be said.
    desc.reads.push(Declared::test(3, vec![]));
    assert_eq!(found(&desc, op::READ, 4, 0x1000, 0x40), None);
}

/// F3's footprint: a unit's writes are unread when the next op, on any unit (its own too),
/// neither reads nor overwrites them; a move that cannot be placed touches everything, and the
/// last op has no next op.
#[test]
fn an_ops_writes_are_unread_only_where_the_next_op_touches_none_of_them() {
    let _probes = probes_read();
    let unknown = [0xEE, 0, 0, 0, 0, 0, 0, 0];
    let c = capture(
        4,
        &[
            vec![
                Some(vec![write(0)]),      // read back on its own unit
                Some(vec![write(0x1000)]), // ends where the next read starts
                Some(vec![write(0x2000)]), // overwritten in part
                Some(vec![read(0x2000)]),  // writes nothing
            ],
            vec![
                Some(vec![read(0)]),
                Some(vec![read(0x1040)]),
                Some(vec![write(0x2020)]),
                None,
            ],
            vec![Some(vec![unknown]), None, None, None],
            vec![Some(vec![local()]), None, None, None],
        ],
    );
    let a = analyse(&c, &coords(4), &BTreeSet::new());
    let got: Vec<Vec<(u16, bool)>> = a
        .unread
        .iter()
        .map(|m| m.iter().map(|(&u, &f)| (u, f)).collect())
        .collect();
    assert_eq!(
        got,
        [
            vec![(0, false), (1, true), (2, false), (3, true)],
            // The next op cannot be placed: it may touch anything.
            vec![(0, false), (1, false), (2, false)],
            // Its own move cannot be placed.
            vec![(0, false)],
            // The last op.
            vec![(0, false)],
        ]
    );
    assert!(a
        .tsv()
        .lines()
        .nth(1)
        .unwrap()
        .ends_with("\t0:0,1:1,2:0,3:1"));
}

#[test]
fn a_list_may_read_ahead_before_an_arrival_only_where_no_peer_touches_its_l1() {
    let _probes = probes_read();
    let ring: u32 = 0x10_0000;
    let c = capture(
        3,
        &[vec![
            Some(vec![local()]),
            // Unit 1 reads unit 0's L1 below the ring and writes unit 2's at it.
            Some(vec![
                l1(op::READ_L1, 0, ring - 0x1000),
                l1(op::WRITE_L1, 2, ring),
            ]),
            Some(vec![read(0)]),
        ]],
    );
    let at = coords(3);
    let r = |lo: u32, hi: u32| u64::from(lo)..u64::from(hi);
    assert!(
        !others_touch_l1(&c, 0, 0, r(ring, ring + 0x8000), &at),
        "above the read"
    );
    assert!(
        others_touch_l1(&c, 0, 0, r(ring - 0x1000, ring), &at),
        "over the read"
    );
    assert!(
        !others_touch_l1(&c, 0, 2, r(ring - 0x8000, ring), &at),
        "below the write"
    );
    assert!(
        others_touch_l1(&c, 0, 2, r(ring, ring + 64), &at),
        "over the write"
    );
    assert!(
        !others_touch_l1(&c, 0, 1, 0..u64::MAX, &at),
        "its own moves are not a peer's"
    );
    // A move the host cannot place keeps every list after the arrival.
    let c = capture(
        2,
        &[vec![
            Some(vec![local()]),
            Some(vec![[0x7F, 0, 0, 0, 0, 0, 0, 0]]),
        ]],
    );
    assert!(others_touch_l1(&c, 0, 0, 0..1, &coords(2)));
    // Where a list's reads land: a `READ` and a `READ_L1`, and a list that does more.
    let list = [
        [op::READ, 0, 0, 0x2000, 0x8000, 0x800, 0, 0],
        [op::WAIT, 0, 0, 0, 0, 0, 0, 0],
        l1(op::READ_L1, 1, 0x9000),
    ];
    assert_eq!(landing(&list), Some(0x1000..0x8800));
    assert_eq!(landing(&[write(0)]), None, "a write is not a read ahead");
}

/// Every fixed credit word has an owner: operand reuse's are the session's, the mesh's an
/// outside agent's; an address outside the table (a channel's word in an op's L1) is none.
#[test]
fn every_credit_word_is_owned() {
    let _probes = probes_read();
    use crate::tile_op::reuse::{FREED, FREED_B, READY, READY_B};
    use tt_isa::dm::credit_word;
    for i in [READY, FREED[0], FREED[1], READY_B, FREED_B[0], FREED_B[1]] {
        assert_eq!(
            credit_owner_at(credit_word(i)),
            Some(CreditWord::Session),
            "{i}"
        );
        assert!(!signals_agent([
            op::WAIT_CREDIT,
            credit_word(i),
            1,
            0,
            0,
            0,
            0,
            0
        ]));
    }
    for i in [crate::mesh::BELL, crate::mesh::ARRIVED] {
        assert_eq!(
            credit_owner_at(credit_word(i)),
            Some(CreditWord::Agent),
            "{i}"
        );
        assert!(signals_agent([
            op::WAIT_CREDIT,
            credit_word(i),
            1,
            0,
            0,
            0,
            0,
            0
        ]));
        assert!(signals_agent([
            op::CREDIT,
            1,
            2,
            credit_word(i),
            1,
            0,
            0,
            0
        ]));
    }
    assert_eq!(credit_owner_at(tt_isa::dm::CREDITS_END as u32), None);
    assert_eq!(credit_owner_at(tt_isa::dm::CREDITS as u32 - 16), None);
}

/// A joined op's parts held to its moves ([`check_parts`]): within one op, a unit reading or
/// overwriting what another unit wrote is refused (each kind of dependency, naming the parts
/// that declare the bytes); the same unit doing so, parts touching disjoint bytes, parts that
/// only read the same bytes, an op of one part and an op an agent moves are not.
#[test]
fn a_joined_op_whose_parts_depend_across_units_is_refused() {
    let _probes = probes_read();
    let x = 0x4000u32;
    let declared =
        |serial, at: u32| crate::graph::Declared::test(serial, vec![(0, u64::from(at), 64)]);
    let part = |reads: Vec<crate::graph::Declared>, writes: Vec<crate::graph::Declared>| {
        crate::graph::OpDesc {
            reads,
            writes,
            ..crate::graph::OpDesc::test()
        }
    };
    // Op 0 of two parts on units 0 and 1, each unit's entries given; op 1 after it.
    let check = |u0: Vec<[u32; 8]>, u1: Vec<[u32; 8]>, desc: crate::graph::OpDesc| {
        let mut c = capture(
            2,
            &[
                vec![Some(u0), Some(u1)],
                vec![Some(vec![local()]), Some(vec![local()])],
            ],
        );
        c.ops[0].desc = std::sync::Arc::new(desc);
        check_parts(&c, &coords(2))
    };
    let two = |p0: crate::graph::OpDesc, p1: crate::graph::OpDesc| {
        crate::graph::OpDesc::ordered("joined", [p0, p1])
    };
    // Part 0 writes `x` on unit 0, part 1 reads it on unit 1: refused, naming both parts.
    let raw = two(
        part(vec![], vec![declared(1, x)]),
        part(vec![declared(1, x)], vec![]),
    );
    let found = check(vec![write(x)], vec![read(x)], raw.clone());
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].contains("op 0")
            && found[0].contains("unit 0 writes")
            && found[0].contains("reads"),
        "{found:?}"
    );
    assert!(found[0].contains("written by parts [0]") && found[0].contains("read by parts [1]"));
    // Write after read and write after write, across units: refused.
    assert_eq!(check(vec![read(x)], vec![write(x)], raw.clone()).len(), 1);
    assert_eq!(check(vec![write(x)], vec![write(x)], raw.clone()).len(), 1);
    // The same unit writes and then reads: its stream orders them.
    assert!(check(vec![write(x), read(x)], vec![local()], raw.clone()).is_empty());
    // Disjoint bytes, and the same bytes only read: independent parts.
    assert!(check(vec![write(x)], vec![read(x + 0x1000)], raw.clone()).is_empty());
    assert!(check(vec![read(x)], vec![read(x)], raw.clone()).is_empty());
    // An op of one part is an op as before (its units do not depend on each other by
    // construction), and an agent's folded op is ordered by its agent.
    let one = part(vec![declared(1, x)], vec![declared(1, x)]);
    assert!(check(vec![write(x)], vec![read(x)], one).is_empty());
    assert!(check(vec![write(x)], vec![read(x)], raw.clone().moved_by("E1")).is_empty());
    // A move it cannot place, inside a joined op, is refused too: it could hide a dependency.
    let found = check(vec![[0xEE, 0, 0, 0, 0, 0, 0, 0]], vec![read(x)], raw);
    assert!(found[0].contains("cannot place"), "{found:?}");
}

/// The declarations' half ([`crate::graph::OpDesc::part_conflict`]): a later part reading what
/// an earlier writes, or writing what it reads or writes, is a conflict (a view is its tensor);
/// parts sharing only what they read are not, nor an op of one part or an agent's.
#[test]
fn a_joined_op_s_declared_parts_name_their_dependency() {
    use crate::graph::{Declared, OpDesc, PartConflict};
    let d = |serial| Declared::test(serial, Vec::new());
    let part = |reads: Vec<Declared>, writes: Vec<Declared>| OpDesc {
        reads,
        writes,
        ..OpDesc::test()
    };
    let a = part(vec![d(1), d(2)], vec![d(3)]);
    let b = part(vec![d(1), d(2)], vec![d(4)]);
    let joined = OpDesc::ordered("joined", [a.clone(), b.clone()]);
    assert_eq!(joined.parts.len(), 2);
    assert_eq!(joined.reads.len(), 4);
    assert_eq!(joined.part_conflict(), None, "they share only reads");
    let conflict = |e, l, t, how| PartConflict {
        earlier: e,
        later: l,
        tensor: Declared::test(t, Vec::new()).id,
        how,
    };
    let reads_3 = part(vec![d(3)], vec![d(5)]);
    assert_eq!(
        OpDesc::ordered("j", [a.clone(), b.clone(), reads_3]).part_conflict(),
        Some(conflict(0, 2, 3, "reads"))
    );
    let writes_1 = part(vec![], vec![d(1)]);
    assert_eq!(
        OpDesc::ordered("j", [a.clone(), writes_1.clone()]).part_conflict(),
        Some(conflict(0, 1, 1, "writes"))
    );
    // Joined one at a time, the same parts.
    assert_eq!(a.clone().join(b.clone()).parts, joined.parts);
    assert_eq!(
        a.clone().join(b.clone()).join(writes_1.clone()).parts.len(),
        3
    );
    assert_eq!(OpDesc::ordered("j", [a.clone()]).part_conflict(), None);
    assert_eq!(
        OpDesc::ordered("j", [a, writes_1])
            .moved_by("E1")
            .part_conflict(),
        None
    );
}
