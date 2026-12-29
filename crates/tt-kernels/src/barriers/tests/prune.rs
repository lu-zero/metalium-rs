//! Pruned streams: merged runs, renumbered barriers, refused waits.

use super::*;

use std::collections::BTreeSet;

use tt_isa::dm::op;

#[test]
fn pruning_merges_a_run_and_renumbers_its_barriers() {
    let _probes = probes_read();
    let x = 0x40_0000;
    // Op 0 on units 0 and 1, op 1 on unit 1 alone (its own tiles), op 2 on unit 0 reading
    // what unit 1 wrote in op 1, op 3 on unit 2 alone.
    let ops = vec![
        vec![Some(vec![write(x)]), Some(vec![write(x + 64)]), None],
        vec![None, Some(vec![read(x + 64), write(x + 128)]), None],
        vec![Some(vec![read(x + 128)]), None, None],
        vec![None, None, Some(vec![local()])],
    ];
    let mut c = capture(3, &ops);
    let a = analyse(&c, &coords(3), &BTreeSet::new());
    assert_eq!(a.classes, [Class::Unneeded, Class::Full, Class::Unneeded]);
    let keep = keep_from(&a);
    assert_eq!(keep, [false, true, false, true]);
    // As the session sets them in the profile mode (F3): one op each.
    for (o, unread) in c.ops.iter_mut().zip(&a.unread) {
        o.writes_unread = unread.iter().map(|(&u, &f)| (u, [f as u16, 1])).collect();
    }
    let p = prune(&mut c, &keep).unwrap();
    assert_eq!(p.ops, [4, 2]);
    // Run 0 (ops 0-1): units 0 and 1 arrive, target 2; run 1 (ops 2-3): units 0 and 2, 4.
    assert_eq!(p.arrivals, [5, 4]);
    assert_eq!(c.barriers, 4);
    assert_eq!(barriers_of(&c, 0), [(2, false, 0), (4, false, 0)]);
    // Unit 1: its arrival at op 0 goes, its wait before op 1 (for op 0) stands for nothing.
    assert_eq!(barriers_of(&c, 1), [(2, false, 0), (4, true, 1)]);
    // Unit 2: its wait before op 3 is for run 0, then it arrives at run 1.
    assert_eq!(barriers_of(&c, 2), [(2, true, 1), (4, false, 0)]);
    // The ops: two, each unit's range its entries.
    assert_eq!(c.ops.len(), 2);
    assert_eq!(c.ops[0].label, "l + l");
    // A run's unread writes are its ops' summed: unit 0's write in op 0 ends where op 1's
    // read starts; unit 1's are read by ops 1 and 2; op 2 writes nothing and op 3 is last.
    assert_eq!(c.ops[0].writes_unread, [(0, [1, 1]), (1, [0, 2])]);
    assert_eq!(c.ops[1].writes_unread, [(0, [1, 1]), (2, [0, 1])]);
    for (u, uc) in c.units.iter().enumerate() {
        let covered: usize = c.ops.iter().map(|o| o.entries[u].len()).sum();
        let trailing = uc.stream.len() - c.ops.iter().map(|o| o.entries[u].end).max().unwrap();
        assert_eq!(
            covered + trailing,
            uc.stream.len(),
            "unit {u}: every entry is an op's or the end's"
        );
    }
}

#[test]
fn a_wait_for_a_run_its_unit_arrives_at_later_is_refused() {
    let _probes = probes_read();
    // A stream whose arrival at op 0 is missing, and whose wait for op 1 sits before op 1's
    // own arrival: the checks refuse it, and nothing changes.
    let mut c = capture(
        2,
        &[
            vec![Some(vec![local()]), Some(vec![local()])],
            vec![Some(vec![local()]), Some(vec![local()])],
        ],
    );
    c.units[1]
        .stream
        .insert(1, [op::BARRIER, 4, 1, 2, 1, 1, 1, 0]);
    for o in &mut c.ops {
        let r = &mut o.entries[1];
        *r = if r.start == 0 {
            0..r.end + 1
        } else {
            r.start + 1..r.end + 1
        };
    }
    let before = c.units[1].stream.clone();
    assert!(prune(&mut c, &[false, true]).is_err());
    assert_eq!(c.units[1].stream, before);
}
