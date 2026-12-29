//! The fast path against the general one.

/// A list's plain `READ` on RISCV B (`read_one` in the mover) is its plan's request read from the
/// chip's table, and goes to the general path only where that gives none. This holds it to the
/// general path, `Entry::decode` and then the move, for every form a plain read can take: every
/// length up to 130 bytes and every last partial tile, both sides of one request's limit, odd but
/// congruent addresses, both ends of a channel and of L1, channels and ports out of range, chips
/// with channels missing, and the two words a read leaves unused not zero. One request where the
/// plan makes one; the same refusal where it refuses; `None` only for no bytes or more than one
/// request, which the mover gives the general path whole.
#[test]
fn a_plain_read_entry_is_what_the_general_path_makes() {
    extern crate std;
    use super::*;
    use crate::noc::niu::{self, DramMove, Niu, TxnId};
    use std::{format, vec::Vec};
    let txn = TxnId::new(TXN_B).unwrap();
    let me = (3u8, 4u8);
    let general = |usable: u32, w: [u32; 8]| -> Result<Vec<niu::DramRequest>, u32> {
        let Entry::Move { descriptor: d, .. } = Entry::decode(usable, w)? else {
            panic!("a READ decodes to a move: {w:x?}");
        };
        let port = d.range.channel().port_for(Niu::Noc0, d.port);
        let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
            .map_err(|_| error::ALIGNMENT)?;
        Ok(mv.words().collect())
    };
    let end = crate::dram::CHANNEL_BYTES as u32;
    let l1_end = crate::tensix::L1_SIZE as u32;
    let mut lens: Vec<u32> = (0..=130).collect();
    for tile in [2112u32, 4160, 16384] {
        lens.extend((1..64).map(|short| tile - short));
    }
    lens.extend([2112, 4160, 16384, 16385, 16448, 40_000, u32::MAX]);
    let places = |len: u32| {
        [
            (0x4000, 0x2_0000),
            (0x4041, 0x2_0001),
            (0x4040, 0x2_0000),
            (0x4000, 0x2_0010),
            (end.wrapping_sub(len), 0x2_0000 + end.wrapping_sub(len) % 64),
            (
                end.wrapping_sub(len) + 64,
                0x2_0000 + end.wrapping_sub(len) % 64,
            ),
            (
                0x4000 + l1_end.wrapping_sub(len) % 64,
                l1_end.wrapping_sub(len),
            ),
            (0x4000, (l1_end.wrapping_sub(len) + 64) & !63),
            (u32::MAX - 63, 0x2_0000 + 1),
        ]
    };
    let mut seen = [0usize; 4];
    for usable in [0xFFu32, 0b1011_0110] {
        let plan = ReadPlan::new(usable, me, txn);
        let table = plan.table();
        for len in lens.iter().copied() {
            for (offset, l1) in places(len) {
                for channel in [0u32, 1, 3, 7, 8, 255, 256, u32::MAX] {
                    for port in [0u32, 2, 3, 4, u32::MAX] {
                        for spare in [[0u32, 0], [1, u32::MAX]] {
                            let w = [op::READ, channel, port, offset, l1, len, spare[0], spare[1]];
                            let want = general(usable, w);
                            let got = plan.read_from(&table, channel, port, offset, l1, len);
                            let case = format!("{w:x?} on {usable:#x}");
                            match (got, &want) {
                                (Ok(Some(r)), Ok(requests)) => {
                                    assert_eq!(requests.as_slice(), [r], "{case}");
                                    seen[0] += 1;
                                }
                                (Err(code), Err(refused)) => {
                                    assert_eq!(code, *refused, "{case}");
                                    seen[1] += 1;
                                }
                                (Ok(None), Ok(requests)) => {
                                    assert!(requests.len() > 1, "{case}: {requests:x?}");
                                    seen[2] += 1;
                                }
                                // The mover hands it to the general path, whose refusal it gives.
                                (Ok(None), Err(refused)) => {
                                    assert!(len == 0 || len > niu::MAX_REQUEST_BYTES, "{case}");
                                    if len == 0 {
                                        assert_eq!(*refused, error::LENGTH, "{case}");
                                    }
                                    seen[3] += 1;
                                }
                                (got, want) => panic!("{case}: {got:x?} against {want:x?}"),
                            }
                        }
                    }
                }
            }
        }
    }
    // Every outcome, many times.
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}

/// A [`ReadTable`]'s read is its plan's ([`ReadPlan::read`]), request for request and refusal
/// for refusal, over every channel and port and at every edge of the plan's checks, on chips
/// with channels missing.
#[test]
fn a_read_table_reads_as_its_plan_does() {
    use super::*;
    let txn = crate::noc::niu::TxnId::new(TXN_B).unwrap();
    let end = crate::dram::CHANNEL_BYTES as u32;
    let l1_end = crate::tensix::L1_SIZE as u32;
    for usable in [0xFFu32, 0b1011_0110, 0b0000_0001] {
        let plan = ReadPlan::new(usable, (3, 4), txn);
        let table = plan.table();
        assert_eq!(table, ReadTable::new(usable));
        assert_eq!(table.usable(), usable);
        for channel in 0..10u32 {
            for port in 0..4u32 {
                for (offset, l1, len) in [
                    (0x4000, 0x2_0000, 2112),
                    (0x4000, 0x2_0000, 0),
                    (0x4000, 0x2_0000, 16384),
                    (0x4000, 0x2_0000, 16385),
                    (end - 2112, 0x2_0000, 2112),
                    (end - 2111, 0x2_0000, 2112),
                    (0x4010, 0x2_0000, 2112),
                    (0x4000, l1_end - 2112, 2112),
                    (0x4000, l1_end - 2111 + 63, 2112),
                    (u32::MAX - 64, 0x2_0000, 2112),
                ] {
                    assert_eq!(
                        plan.read_from(&table, channel, port, offset, l1, len),
                        plan.read(channel, port, offset, l1, len),
                        "{usable:#x} channel {channel} port {port} {offset:#x} {l1:#x} {len}"
                    );
                }
            }
        }
    }
}

/// One table serves every tile and every read ID on its chip (RISCV B keeps one): a plan of
/// another tile or ID reads from it as that plan reads alone; a table of another chip's
/// channels does not; and the empty table, a chip with no channels, refuses every read.
#[test]
fn one_read_table_serves_every_tile_and_id_of_its_chip() {
    use super::*;
    use crate::noc::niu::TxnId;
    for usable in [0xFFu32, 0b1011_0110] {
        let table = ReadTable::new(usable);
        for (me, id) in [
            ((3, 4), TXN_B),
            ((1, 2), TXN_B),
            ((7, 9), TXN_B + 1),
            ((1, 2), 0),
        ] {
            let plan = ReadPlan::new(usable, me, TxnId::new(id).unwrap());
            for channel in 0..8u32 {
                for port in 0..3u32 {
                    assert_eq!(
                        plan.read_from(&table, channel, port, 0x4000, 0x2_0000, 2112),
                        plan.read(channel, port, 0x4000, 0x2_0000, 2112),
                        "{usable:#x} {me:?} id {id} channel {channel} port {port}"
                    );
                }
            }
        }
    }
    let plan = ReadPlan::new(0xFF, (3, 4), TxnId::new(TXN_B).unwrap());
    assert_eq!(
        plan.read_from(&ReadTable::new(0b0000_0001), 5, 0, 0x4000, 0x2_0000, 2112),
        Err(error::RANGE),
        "a channel the table's chip lacks"
    );
    assert_eq!(ReadTable::EMPTY, ReadTable::new(0));
    for channel in 0..8u32 {
        assert_eq!(
            plan.read_from(&ReadTable::EMPTY, channel, 0, 0x4000, 0x2_0000, 2112),
            Err(error::RANGE)
        );
    }
}

/// [`ReadPlan::request`] is the mover's general path for every read of one request: an entry
/// decoded ([`Descriptor::decode`]), its port the one B's NoC owns, its move made
/// ([`crate::noc::niu::DramMove::new`], a refusal [`error::ALIGNMENT`]) and that move's one
/// request -- word for word, refusal for refusal, over entries at and past every edge the
/// checks draw (channels the chip lacks, ports, a channel's end, L1's end, congruence,
/// request size) on chips with channels missing.
/// The gather probe's unchecked request ([`ReadPlan::read_unchecked`]) is the checked one
/// wherever the checks pass, the port B's NoC owns included (SYS-1419), on chips with
/// channels missing; a channel the chip lacks makes none.
#[test]
fn an_unchecked_read_is_the_checked_one_where_the_checks_pass() {
    use super::*;
    let txn = crate::noc::niu::TxnId::new(TXN_B).unwrap();
    for usable in [0xFFu32, 0b1011_0110] {
        let plan = ReadPlan::new(usable, (1, 2), txn);
        for channel in 0..8u32 {
            for port in 0..3u32 {
                let checked = plan.read(channel, port, 0x4000, 0x2_0000, 2112);
                let unchecked = plan.read_unchecked(channel, port, 0x4000, 0x2_0000, 2112);
                match checked {
                    Ok(Some(r)) => {
                        assert_eq!(unchecked, Some(r), "{usable:#x} {channel} {port}")
                    }
                    _ => assert_eq!(unchecked, None, "{usable:#x} {channel} {port}"),
                }
            }
        }
    }
    assert_eq!(probe_gather::modes(probe_gather::MAGIC | 3), 3);
    assert_eq!(
        probe_gather::modes(0x1234_0003),
        0,
        "a stale word means nothing"
    );
}

#[test]
fn a_read_plan_makes_what_the_general_path_makes() {
    use super::*;
    use crate::noc::niu::{self, DramMove, Niu, TxnId};
    let reference = |usable: u32, me: (u8, u8), txn: TxnId, e: [u32; 8]| {
        if e[0] != op::READ || e[5] == 0 || e[5] > niu::MAX_REQUEST_BYTES {
            return Ok(None);
        }
        let d = Descriptor::decode(usable, e[0], e[1], e[2], e[3], e[4], e[5])?;
        let port = d.range.channel().port_for(Niu::Noc0, d.port);
        let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
            .map_err(|_| error::ALIGNMENT)?;
        let mut words = mv.words();
        let r = words
            .next()
            .expect("a move of at least one byte has a request");
        assert!(words.next().is_none(), "one request");
        Ok(Some(r))
    };
    let top = crate::dram::CHANNEL_BYTES as u32;
    let l1_top = crate::tensix::L1_SIZE as u32;
    let lens = [0u32, 1, 64, 2112, 4160, 16384, 16385];
    let offsets = |len: u32| {
        [
            0,
            64,
            65,
            64 << 20,
            top.wrapping_sub(len),
            top.wrapping_sub(len) + 64,
            top,
            u32::MAX - 63,
        ]
    };
    let l1s = |len: u32| {
        [
            0u32,
            0x2_0000,
            0x2_0001,
            l1_top - len,
            l1_top - len + 64,
            l1_top,
        ]
    };
    let mut seen = [0usize; 3];
    for usable in [0xFFu32, 0x0F, 0xF1, 0] {
        for (me, txn) in [((1u8, 2u8), TXN_B), ((16, 11), TXN_PREFETCH)] {
            let txn = TxnId::new(txn).unwrap();
            let plan = ReadPlan::new(usable, me, txn);
            for what in [op::READ, op::WRITE, op::READ_TRANSPOSED] {
                for channel in [0u32, 3, 4, 7, 8, 255, 256] {
                    for port in 0..5u32 {
                        for len in lens {
                            for offset in offsets(len) {
                                for l1 in l1s(len) {
                                    let e = [what, channel, port, offset, l1, len, 0, 0];
                                    let want = reference(usable, me, txn, e);
                                    assert_eq!(plan.request(&e), want, "{e:x?} on {usable:#x}");
                                    seen[match want {
                                        Ok(Some(_)) => 0,
                                        Ok(None) => 1,
                                        Err(_) => 2,
                                    }] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Every outcome taken, many times.
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}
