//! The session's unit tests that need no card.

/// A list refused for room is scattered only where packing the capture's programs would make
/// the run it lacks; a run already as large as the list (step305's `Chunk{16, 128}` after a
/// clear: 10,912 bytes for 10,864) or bytes that no packing frees are crowded, so the retry
/// spreads the ops rather than clearing again.
#[test]
fn a_refusal_is_scattered_only_where_packing_makes_the_run() {
    use super::programs::room_refusal;
    use crate::program_cache::Room;
    use crate::tensor::TensorError;
    use crate::trace::TraceError;
    let kind = |protected, largest, needed| {
        let room = Room {
            region: 245_760,
            held: protected,
            protected,
            largest,
            ..Room::default()
        };
        match room_refusal(&room, needed, String::new()) {
            TensorError::Trace(TraceError::ProgramsScattered(_)) => "scattered",
            TensorError::Trace(TraceError::ProgramsCrowded(_)) => "crowded",
            TensorError::Shape(_) => "shape",
            other => panic!("{other:?}"),
        }
    };
    // step305's two refusals: the first, before a clear; the second, after it.
    assert_eq!(kind(234_848, 7_120, 10_864), "scattered");
    assert_eq!(kind(234_848, 10_912, 10_864), "crowded");
    assert_eq!(
        kind(240_000, 5_760, 10_864),
        "crowded",
        "no packing frees it"
    );
    assert_eq!(kind(0, 0, 300_000), "shape", "no capture in progress");
}

/// A product's time is the difference of two traces a copy; a difference that does not
/// resolve (the longer trace no slower, or barely) is no time at all, never a tiny one that a
/// measured choice would take.
#[test]
fn a_product_time_that_does_not_resolve_is_none() {
    use super::measure::product_time;
    assert_eq!(product_time(100.0, 300.0, 2), Some((100.0, true)));
    // Two products of 1,150 us and 200 more; then the shorter trace held up for 1.5 ms.
    assert_eq!(product_time(2500.0, 4800.0, 2), Some((1150.0, true)));
    assert_eq!(product_time(4000.0, 4800.0, 2), Some((400.0, false)));
    assert_eq!(product_time(100.0, 100.0, 1), None);
    assert_eq!(product_time(100.0, 90.0, 1), None);
    assert_eq!(product_time(1000.0, 1000.5, 1), None);
    assert_eq!(product_time(f64::NAN, 10.0, 1), None);
}

#[test]
fn retired_settings_are_refused_by_name() {
    assert!(super::refuse_retired_settings(|_| None).is_ok());
    let e = super::refuse_retired_settings(|v| (v == "TT_SUB_TRACES").then(|| "1".into()))
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("TT_SUB_TRACES=1: layer sub-traces were retired"),
        "{e}"
    );
}

use super::bringup::healthy_tiles;
use super::segments::{control_segments, streaming_segments, transfer_segments};
use super::{SessionError, Spread};
use crate::runtime::{self, RunError};
use crate::tensor::Step;
use tt_isa::isa::Instruction;

#[test]
fn a_spread_gives_an_op_between_one_unit_and_all_of_them() {
    for units in [1, 4, 120] {
        assert_eq!(Spread::All.units_for(0, units), units);
        assert_eq!(Spread::All.units_for(1 << 20, units), units);
        assert_eq!(Spread::Fixed(2).units_for(1 << 20, units), 2.min(units));
        assert_eq!(Spread::Fixed(0).units_for(1, units), 1);
        assert_eq!(Spread::Fixed(1000).units_for(1, units), units);
        // One unit for each share of the work, rounded up, never none.
        let work = |share, min| Spread::Work { share, min };
        assert_eq!(work(8, 0).units_for(0, units), 1);
        assert_eq!(work(8, 1).units_for(8, units), 1);
        assert_eq!(work(8, 1).units_for(9, units), 2.min(units));
        assert_eq!(work(8, 1).units_for(8 * 1000, units), units);
        assert_eq!(work(0, 1).units_for(3, units), 3.min(units));
        // The floor: a small op still gets `min` units, a large one more.
        assert_eq!(work(64, 2).units_for(1, units), 2.min(units));
        assert_eq!(work(64, 2).units_for(64 * 5, units), 5.min(units));
    }
}
use std::sync::Arc;
use tt_isa::dm::{op, LIST_MAX};

fn list(n: usize, tag: u32) -> Step {
    Step::List {
        what: "test",
        entries: vec![[op::READ, tag, 0, 0, 0, 0, 0, 0]; n],
    }
}

fn ops(s: &super::segments::Segment) -> Vec<u32> {
    s.entries.iter().map(|e| e[0]).collect()
}

#[test]
fn capture_rebases_headers_without_treating_tensor_payloads_as_commands() {
    use tt_isa::dm::record;
    let entries = [
        [record::READ_RUN, 0, 0, 0, 0, 0, 0, 0],
        [op::KERNEL, 999, 888, 777, 666, 555, 444, 333],
        [op::LAUNCH, 999, 888, 777, 666, 555, 444, 333],
        [op::LAUNCH, 0, 16, 1, 32, 1, 48, 1],
        [op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0],
    ];
    let mut held = Vec::new();
    let captured =
        super::segments::capture_commands(&entries, u32::MAX, |address| held.push(address))
            .unwrap();
    assert_eq!(&captured[..3], &entries[..3]);
    assert_eq!(captured[3][1], 1);
    assert_eq!(captured[4][1], 1);
    assert_eq!(held, [16, 32, 48]);
    assert!(super::segments::capture_commands(&entries[..2], 0, |_| {}).is_err());
}

#[test]
fn compute_without_a_resident_ownership_region_is_rejected() {
    let kernel = |words| Step::Kernel {
        roles: Arc::new([vec![tt_isa::sfpu::nop(); words], Vec::new(), Vec::new()]),
        init: Vec::new(),
        mop: Box::new([None; 3]),
        loops: Default::default(),
        half: None,
    };
    let cache = tt_isa::l1::PROGRAM_CACHE.len();
    let message = |steps| match streaming_segments(steps, cache) {
        Err(crate::tensor::TensorError::Shape(message)) => message,
        other => panic!("expected a rejection, got {:?}", other.map(|s| s.len())),
    };
    // A kernel on its own is not between a gather and a scatter, and
    // nothing precedes it.
    let bare = message(vec![kernel(1)]);
    assert!(bare.contains("after `` cannot form"), "{bare}");
    assert!(
        bare.contains("not between a gather list and a scatter list"),
        "{bare}"
    );
    // One over half the cache is named by size, after the list before it.
    let oversized = (cache / 2 / 4 + 1) as usize;
    let big = message(vec![list(1, 1), kernel(oversized), list(1, 2)]);
    assert!(big.contains("after `test` cannot form"), "{big}");
    assert!(
        big.contains(&format!("a role program of {oversized} words exceeds half")),
        "{big}"
    );
}

/// A transfer step: `batches` batches of one read and one write each.
fn transfer(what: &'static str, depth: u16, batches: usize, side: usize) -> Step {
    Step::Transfer {
        what,
        depth,
        batches: (0..batches)
            .map(|_| crate::tensor::TransferBatch {
                read: vec![[op::READ, 0, 0, 0x40, 0x2_0040, 64, 0, 0]; side],
                write: vec![[op::WRITE, 0, 0, 0x40, 0x2_0040, 64, 0, 0]; side],
            })
            .collect(),
    }
}

#[test]
fn transfers_are_kernelless_packets_that_pass_the_ownership_rules() {
    use tt_isa::dataflow::{Action, Release, Stream};
    for depth in [1u16, 2] {
        let segments = transfer_segments(vec![
            transfer("upload", depth, 5, 3),
            transfer("copy", depth, 2, 4),
        ]);
        assert_eq!(segments.len(), 1, "both fit one packet");
        let packet = &segments[0];
        assert!(packet.streaming && packet.kernels.is_empty() && packet.kernel_roles.is_empty());
        assert_eq!(packet.steps, 2);
        assert_eq!(packet.entries[0][3], depth as u32);
        assert_eq!(
            tt_isa::dataflow::packet_length(packet.entries[0]),
            Ok(packet.entries.len())
        );
        crate::dm::check_pair(&packet.entries).unwrap();
        // Every credit is the transfer channel's; no launch, no join.
        for entry in &packet.entries[1..] {
            assert!(
                !matches!(entry[0], op::LAUNCH | op::KERNEL_WAIT),
                "a transfer runs no kernel"
            );
            if entry[0] == op::CB {
                assert_eq!(entry[1], Stream::Transfer.word());
            }
        }
        // At depth two a drain separates the transfers; at depth one the
        // next reserve already waits for the last pop.
        let drains: Vec<u32> = packet
            .entries
            .iter()
            .filter(|e| e[0] == op::RELEASED)
            .map(|e| {
                assert_eq!(e[2], Release::Transferred.word());
                e[1]
            })
            .collect();
        assert_eq!(drains, if depth == 2 { vec![5] } else { vec![] });
        // Credits that cannot block are left out: the first `depth`
        // batches' reserves, and the last batch's pop.
        let count = |range: std::ops::Range<usize>, action: u32| {
            packet.entries[range]
                .iter()
                .filter(|e| e[0] == op::CB && e[2] == action)
                .count()
        };
        let writer_at = 1 + packet.entries[0][1] as usize;
        let all = 1..packet.entries.len();
        assert_eq!(
            count(1..writer_at, Action::Reserve.word()),
            7 - depth as usize
        );
        assert_eq!(count(1..writer_at, Action::Push.word()), 7);
        assert_eq!(count(writer_at..all.end, Action::Wait.word()), 7);
        assert_eq!(count(writer_at..all.end, Action::Pop.word()), 6);
    }
}

#[test]
fn transfers_of_different_depths_or_too_long_for_one_packet_split_whole_batches() {
    let segments = transfer_segments(vec![transfer("a", 1, 1, 2), transfer("b", 2, 1, 2)]);
    assert_eq!(segments.len(), 2, "a depth change closes the packet");
    // 100 batches of 2 entries a side: 8 entries a batch beside its
    // credits is far over one packet, which closes between batches.
    let segments = transfer_segments(vec![transfer("many", 1, 100, 2)]);
    assert!(segments.len() > 1);
    let mut batches = 0;
    for packet in &segments {
        assert!(
            packet.entries.len() < tt_isa::dm::LIST_MAX as usize,
            "room for a trailer"
        );
        crate::dm::check_pair(&packet.entries).unwrap();
        batches += packet
            .entries
            .iter()
            .filter(|e| e[0] == op::CB && e[2] == 2)
            .count();
    }
    assert_eq!(batches, 100, "every batch pushed once, none split");
}

#[test]
fn a_transfer_between_lists_keeps_its_place() {
    let list = |what| Step::List {
        what,
        entries: vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]],
    };
    let segments = streaming_segments(
        vec![list("before"), transfer("t", 1, 1, 1), list("after")],
        tt_isa::l1::PROGRAM_CACHE.len(),
    )
    .unwrap();
    let order: Vec<(&str, bool)> = segments.iter().map(|s| (s.what, s.streaming)).collect();
    assert_eq!(order, [("before", false), ("t", true), ("after", false)]);
}

#[test]
fn a_writer_section_with_a_reader_credit_is_refused() {
    let mut packet = transfer_segments(vec![transfer("t", 1, 1, 1)])
        .remove(0)
        .entries;
    let writer = 1 + packet[0][1] as usize;
    // NC may not push a transfer it consumes.
    packet[writer][2] = tt_isa::dataflow::Action::Push.word();
    assert!(crate::dm::check_pair(&packet).is_err());
}

/// A depth-two transfer packet, and where its writer section starts.
fn packet() -> (Vec<[u32; 8]>, usize) {
    let packet = transfer_segments(vec![transfer("t", 2, 3, 1)])
        .remove(0)
        .entries;
    let writer = 1 + packet[0][1] as usize;
    (packet, writer)
}

#[test]
fn the_ownership_checks_pass_the_packet_they_break() {
    let (packet, writer) = packet();
    assert!(crate::dm::check_pair(&packet).is_ok());
    // Both sections hold credits, so the cases below change real ones.
    let credit = |from: usize, to: usize| (from..to).find(|&i| packet[i][0] == op::CB);
    assert!(credit(1, writer).is_some() && credit(writer, packet.len()).is_some());
}

/// NC's section may write another tile's L1 (`op::WRITE_L1`) as it writes GDDR; where to is
/// the mover's check (`dm::L1Writes`), not the packet's.
#[test]
fn a_writer_section_may_write_another_tiles_l1() {
    let (mut packet, writer) = packet();
    let at = (writer..packet.len())
        .find(|&i| packet[i][0] == op::WRITE)
        .expect("the writer writes GDDR");
    let from = packet[at][4];
    packet[at] = [op::WRITE_L1, 4, 4, from, from, 64, 0, 0];
    assert!(crate::dm::check_pair(&packet).is_ok());
}

#[test]
fn a_reader_holding_an_output_credit_is_refused() {
    use tt_isa::dataflow::{Action, Stream};
    let (mut packet, writer) = packet();
    let at = (1..writer).find(|&i| packet[i][0] == op::CB).unwrap();
    // The output's producer is T2 and its consumer NC: B is neither.
    for action in [Action::Reserve, Action::Push, Action::Wait, Action::Pop] {
        packet[at][1] = Stream::Output.word();
        packet[at][2] = action.word();
        assert!(crate::dm::check_pair(&packet).is_err(), "{action:?}");
    }
    // Nor does a reader take the transfer's consumer side.
    packet[at][1] = Stream::Transfer.word();
    for action in [Action::Wait, Action::Pop] {
        packet[at][2] = action.word();
        assert!(crate::dm::check_pair(&packet).is_err(), "{action:?}");
    }
}

#[test]
fn a_credit_at_another_capacity_than_the_header_is_refused() {
    let (packet, writer) = packet();
    for section in [1..writer, writer..packet.len()] {
        let at = section.clone().find(|&i| packet[i][0] == op::CB).unwrap();
        for capacity in [1, 3, 0x7fff] {
            let mut changed = packet.clone();
            changed[at][3] = capacity;
            assert!(crate::dm::check_pair(&changed).is_err(), "{capacity}");
        }
    }
}

#[test]
fn a_capacity_of_zero_or_over_the_counters_is_refused() {
    for capacity in [0u32, 0x8000, 0xffff] {
        let (mut packet, _) = packet();
        packet[0][3] = capacity;
        for entry in &mut packet {
            if entry[0] == op::CB {
                entry[3] = capacity;
            }
        }
        assert!(crate::dm::check_pair(&packet).is_err(), "{capacity}");
    }
}

#[test]
fn a_writer_section_may_not_read() {
    let (mut packet, writer) = packet();
    // NC issues on NoC #1 beside a reading B and never reads GDDR itself.
    let at = (writer..packet.len())
        .find(|&i| packet[i][0] == op::WRITE)
        .unwrap();
    packet[at][0] = op::READ;
    assert!(crate::dm::check_pair(&packet).is_err());
}

#[test]
fn a_section_that_does_not_fill_the_packet_is_refused() {
    let (mut packet, _) = packet();
    packet[0][2] += 1;
    assert!(crate::dm::check_pair(&packet).is_err());
    packet[0][2] -= 2;
    assert!(crate::dm::check_pair(&packet).is_err());
}

#[test]
fn streaming_launches_scale_with_regions_and_serialize_slot_reuse() {
    for capacity in [1usize, 2] {
        let mut steps = Vec::new();
        for index in 0..super::GROUP_MAX + 3 {
            steps.push(list(1, 1));
            steps.push(Step::Kernel {
                roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                init: Vec::new(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: (capacity == 2).then_some((index % 2) as u8),
            });
            steps.push(Step::List {
                what: "scatter",
                entries: vec![[op::WRITE, 0, 0, 0, 0, 0, 0, 0]],
            });
        }
        let regions = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
        assert_eq!(regions.len(), 2);
        for region in &regions {
            assert!(region.streaming);
            assert_eq!(region.entries[0][3], capacity as u32);
            assert_eq!(
                tt_isa::dataflow::packet_length(region.entries[0]),
                Ok(region.entries.len())
            );
            assert_eq!(region.kernels, [1]);
            assert_eq!(region.waits.len(), 1);
            // These moves' footprints are not modelled (zero lengths), so
            // each slot reuse waits for NC's release of the batch that
            // last used it; the first `capacity` batches wait for nothing.
            let waits: Vec<[u32; 2]> = region
                .entries
                .iter()
                .filter(|entry| entry[0] == op::RELEASED)
                .map(|entry| [entry[1], entry[2]])
                .collect();
            let batches = region.kernel_roles.len();
            assert_eq!(waits.len(), batches.saturating_sub(capacity));
            for (index, wait) in waits.into_iter().enumerate() {
                assert_eq!(wait, [index as u32 + 1, 0]);
            }
        }
        assert_eq!(regions[0].kernel_roles.len(), super::GROUP_MAX);
        assert_eq!(regions[1].kernel_roles.len(), 3);
    }
}

/// A multicast sender's gather refills the slot it sent an earlier strip from once that send is
/// popped, not once the batch it went ahead of is written out. Where fewer transfers are popped
/// by then, where the refill comes before the reserve, and where it lands on the results, it
/// waits for the batch.
#[test]
fn a_sender_s_refill_waits_for_its_send_and_not_for_that_batch_s_results() {
    use crate::tile_op::multicast::transfer;
    use tt_isa::dataflow::Action;
    const RESULTS: u32 = 0x5_0000;
    let slot = |c: u32| 0x2_0000 + c % 3 * 0x1_0000;
    let read = |to: u32| [op::READ, 0, 0, 0, to, 4096, 0, 0];
    let corners = tt_isa::dm::mcast_corners((1, 2), (2, 3));
    // Batch `c` sends strip `c + 1`, the first one strip 0 too, from a ring of three slots.
    let waits = |refill: &dyn Fn(u32) -> Vec<[u32; 8]>, first: std::ops::Range<u32>| {
        let mut steps = Vec::new();
        for c in 0..6u32 {
            let strips = if c == 0 { first.clone() } else { c + 1..c + 2 };
            let mut scatter = Vec::new();
            for s in strips.clone() {
                scatter.push(transfer(Action::Wait));
                let at = slot(s);
                scatter.push([op::WRITE_L1_MCAST, corners, 0, at, at, 4096, 0, 0]);
                scatter.push(transfer(Action::Pop));
            }
            scatter.push([op::WRITE, 0, 0, 0, RESULTS, 4096, 0, 0]);
            steps.extend([
                Step::List {
                    what: "gather",
                    entries: strips.flat_map(refill).collect(),
                },
                Step::Kernel {
                    roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                    init: Vec::new(),
                    mop: Box::new([None; 3]),
                    loops: Default::default(),
                    half: Some((c % 2) as u8),
                },
                Step::List {
                    what: "scatter",
                    entries: scatter,
                },
            ]);
        }
        let regions = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
        assert_eq!(regions.len(), 1);
        let released = regions[0].entries.iter();
        let released = released.filter(|e| e[0] == op::RELEASED && e[2] == 0);
        released.map(|e| e[1]).collect::<Vec<u32>>()
    };
    let guarded = |s: u32| {
        let [reserve, push] = [Action::Reserve, Action::Push].map(transfer);
        vec![reserve, read(slot(s)), push]
    };
    assert_eq!(waits(&guarded, 0..2), [0u32; 0]);
    // Controls. Batch 2's strip 3 refills strip 0's slot, sent with batch 0, and so on.
    let early = |s: u32| {
        let [reserve, push] = [Action::Reserve, Action::Push].map(transfer);
        vec![read(slot(s)), reserve, push]
    };
    assert_eq!(waits(&early, 0..2), [1, 1, 2, 3]);
    let onto_results = |s: u32| {
        let mut list = guarded(s);
        list.insert(2, read(RESULTS));
        list
    };
    assert_eq!(waits(&onto_results, 0..2), [1, 2, 3, 4]);
}

/// A strip refilled from the slot of the one just before it, whose send the reserve does not
/// guard: the transfer stream is two deep.
#[test]
fn a_reserve_guards_only_the_sends_popped_before_it() {
    use crate::tile_op::multicast::transfer;
    use tt_isa::dataflow::Action;
    let gather = vec![
        transfer(Action::Reserve),
        [op::READ, 0, 0, 0, 0x2_0000, 4096, 0, 0],
    ];
    let corners = tt_isa::dm::mcast_corners((1, 2), (2, 3));
    let scatter = vec![
        transfer(Action::Wait),
        [
            op::WRITE_L1_MCAST,
            corners,
            0,
            0x2_0000,
            0x2_0000,
            4096,
            0,
            0,
        ],
        transfer(Action::Pop),
    ];
    // Batches of one transfer each: batch `k`, after `k` reserves and `k` pops.
    let batch = |k| super::segments::BatchTouch::of(Some(&gather), Some(&scatter), (k, k));
    assert!(!batch(2).waits_for(&batch(0)));
    assert!(batch(2).waits_for(&batch(1)));
    assert!(batch(1).waits_for(&batch(0)));
}

/// A gather that cannot land on what an older batch's scatter reads waits
/// only for that batch's pack, so it overlaps NC's writes; one that can
/// waits for NC's release.
#[test]
fn slot_reuse_waits_for_release_only_where_a_gather_meets_a_scatter() {
    let block = |input: u32, output: u32| {
        let gather = Step::List {
            what: "gather",
            entries: vec![[op::READ, 0, 0, 0, input, 4096, 0, 0]],
        };
        let kernel = Step::Kernel {
            roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
            init: Vec::new(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        };
        let scatter = Step::List {
            what: "scatter",
            entries: vec![[op::WRITE, 0, 0, 0, output, 4096, 0, 0]],
        };
        [gather, kernel, scatter]
    };
    let waits = |steps: Vec<Step>| -> Vec<[u32; 2]> {
        let regions = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
        assert_eq!(regions.len(), 1);
        regions[0]
            .entries
            .iter()
            .filter(|entry| entry[0] == op::RELEASED)
            .map(|entry| [entry[1], entry[2]])
            .collect()
    };
    // Inputs and outputs apart: pack waits only.
    let apart = [
        block(0x2_0000, 0x3_0000),
        block(0x2_0000, 0x3_0000),
        block(0x2_0000, 0x3_0000),
    ];
    assert_eq!(waits(apart.concat()), [[1, 1], [2, 1]]);
    // Outputs where the next gather lands: release waits.
    let shared = [
        block(0x2_0000, 0x2_0800),
        block(0x2_0000, 0x2_0800),
        block(0x2_0000, 0x2_0800),
    ];
    assert_eq!(waits(shared.concat()), [[1, 0], [2, 0]]);
    // A dependent GDDR reload needs NC completion even when its L1
    // destination is separate. A WAIT in the gather conservatively
    // marks this dependency and works for fresh and captured lists.
    let mut dependent = apart;
    for steps in &mut dependent[1..] {
        if let Step::List { entries, .. } = &mut steps[0] {
            entries.insert(0, [op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
        }
    }
    assert_eq!(waits(dependent.concat()), [[1, 0], [2, 0]]);
}

/// The streamed packets' words, pinned: the in-core streams' credits,
/// slot-reuse waits, omitted reserves and dropped pops for depth one and
/// two, kernel regions and transfers, and a mix of both between lists.
/// Re-expressing the streams as channels (`crate::channel`) must leave
/// every word as it is. `TT_BLESS=1` rewrites `golden/stream_packets.txt`.
#[test]
fn streamed_packet_words_are_pinned() {
    use std::fmt::Write;
    let kernel = |half: Option<u8>| Step::Kernel {
        roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
        init: Vec::new(),
        mop: Box::new([None; 3]),
        loops: Default::default(),
        half,
    };
    let block = |input: u32, output: u32, half: Option<u8>| {
        [
            Step::List {
                what: "gather",
                entries: vec![[op::READ, 0, 0, 0, input, 4096, 0, 0]],
            },
            kernel(half),
            Step::List {
                what: "scatter",
                entries: vec![[op::WRITE, 0, 0, 0, output, 4096, 0, 0]],
            },
        ]
    };
    let region = |blocks: usize, depth: u16, input: u32, output: u32| -> Vec<Step> {
        (0..blocks)
            .flat_map(|index| {
                let half = (depth == 2).then_some((index % 2) as u8);
                block(input, output, half)
            })
            .collect()
    };
    let cases: Vec<(&str, Vec<Step>)> = vec![
        ("region, depth 1, apart", region(5, 1, 0x2_0000, 0x3_0000)),
        ("region, depth 1, shared", region(5, 1, 0x2_0000, 0x2_0800)),
        ("region, depth 2, apart", region(7, 2, 0x2_0000, 0x3_0000)),
        ("region, depth 2, shared", region(7, 2, 0x2_0000, 0x2_0800)),
        (
            "region past one group, depth 2",
            region(super::GROUP_MAX + 3, 2, 0x2_0000, 0x3_0000),
        ),
        ("transfer, depth 1", vec![transfer("t1", 1, 5, 2)]),
        ("transfer, depth 2", vec![transfer("t2", 2, 5, 2)]),
        (
            "transfers of both depths",
            vec![
                transfer("a", 2, 3, 1),
                transfer("b", 2, 2, 3),
                transfer("c", 1, 2, 1),
            ],
        ),
        (
            "transfer past one packet",
            vec![transfer("many", 2, 100, 2)],
        ),
        ("mixed", {
            let mut steps = vec![list(2, 1), transfer("x", 2, 3, 1), list(1, 2)];
            steps.extend(region(3, 2, 0x2_0000, 0x2_0800));
            steps.push(transfer("y", 1, 2, 2));
            steps.extend(region(2, 1, 0x2_0000, 0x3_0000));
            steps
        }),
    ];
    let mut dump = String::new();
    for (name, steps) in cases {
        writeln!(dump, "# {name}").unwrap();
        let segments = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
        for segment in segments {
            writeln!(
                dump,
                "segment {} streaming={} resident={} steps={} kernels={:?} waits={:?}",
                segment.what,
                segment.streaming,
                segment.resident,
                segment.steps,
                segment.kernels,
                segment.waits
            )
            .unwrap();
            for entry in &segment.entries {
                let words: Vec<String> = entry.iter().map(|w| format!("{w:x}")).collect();
                writeln!(dump, "  {}", words.join(" ")).unwrap();
            }
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/stream_packets.txt");
    if std::env::var_os("TT_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &dump).unwrap();
    }
    let golden = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!(
            "{} is missing: run streamed_packet_words_are_pinned with TT_BLESS=1",
            path.display()
        )
    });
    assert!(
        golden == dump,
        "the streamed packets' words changed from {}",
        path.display()
    );
}

#[test]
fn separate_lists_share_one_with_a_wait_between_them() {
    let segs = control_segments(vec![list(2, 1), list(1, 2)]);
    assert_eq!(segs.len(), 1);
    assert_eq!(ops(&segs[0]), [op::READ, op::READ, op::WAIT, op::READ]);
    assert!(segs[0].kernels.is_empty() && segs[0].roles.is_none());
}

#[test]
fn a_kernel_needs_no_wait_on_either_side_and_blocks_reuse_its_programs() {
    let roles = Arc::new([Vec::new(), Vec::new(), Vec::new()]);
    let (_, init) = crate::matmul::MatmulSemaphores::alone();
    let block = || {
        vec![
            list(2, 1),
            Step::Kernel {
                roles: roles.clone(),
                init: init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            },
            list(1, 2),
        ]
    };
    let segs = control_segments([block(), block()].concat());
    assert_eq!(segs.len(), 1, "same programs: one list");
    assert_eq!(
        ops(&segs[0]),
        [
            op::READ,
            op::READ,
            op::KERNEL,
            op::READ,
            op::WAIT,
            op::READ,
            op::READ,
            op::KERNEL,
            op::READ
        ]
    );
    assert_eq!(segs[0].kernels, [2, 7]);
}

#[test]
fn kernels_of_different_programs_share_a_list_when_resident() {
    let a = Arc::new([vec![tt_isa::sfpu::nop()], Vec::new(), Vec::new()]);
    let b = Arc::new([vec![tt_isa::sfpu::nop(); 2], Vec::new(), Vec::new()]);
    let (_, init) = crate::matmul::MatmulSemaphores::alone();
    let k = |roles: &Arc<[Vec<Instruction>; 3]>, init: &Vec<runtime::SemaphoreInit>| Step::Kernel {
        roles: roles.clone(),
        init: init.clone(),
        mop: Box::new([None; 3]),
        loops: Default::default(),
        half: None,
    };
    let segs = control_segments(vec![k(&a, &init), list(1, 1), k(&b, &init), k(&a, &init)]);
    assert_eq!(segs.len(), 1, "every program is resident: one list");
    assert!(segs[0].resident);
    assert_eq!(segs[0].kernel_roles.len(), 3);
    // Two distinct program sets, counted once each.
    assert_eq!(segs[0].resident_bytes, 4 + 8);
    // Other semaphore starting values: another setup, so another list.
    let mut other = init.clone();
    other[0].1 = 1;
    assert_eq!(control_segments(vec![k(&a, &init), k(&a, &other)]).len(), 2);
}

#[test]
fn programs_too_large_to_cache_take_the_fixed_slots_one_set_per_list() {
    let words = (tt_isa::l1::PROGRAM_CACHE.len() / 2 / 4 + 1) as usize;
    let big = |n| Arc::new([vec![tt_isa::sfpu::nop(); n], Vec::new(), Vec::new()]);
    let (a, b) = (big(words), big(words + 1));
    let (_, init) = crate::matmul::MatmulSemaphores::alone();
    let k = |roles: &Arc<[Vec<Instruction>; 3]>| Step::Kernel {
        roles: roles.clone(),
        init: init.clone(),
        mop: Box::new([None; 3]),
        loops: Default::default(),
        half: None,
    };
    let segs = control_segments(vec![k(&a), k(&a), k(&b)]);
    assert_eq!(segs.len(), 2);
    assert!(!segs[0].resident && segs[0].kernels.len() == 2);
    // A resident kernel does not join a fixed-slot list either.
    let small = Arc::new([vec![tt_isa::sfpu::nop()], Vec::new(), Vec::new()]);
    assert_eq!(control_segments(vec![k(&a), k(&small)]).len(), 2);
}

#[test]
fn a_list_holds_no_more_resident_programs_than_the_cache() {
    // Each just under the admission bound: two fit the region, three do not.
    let words = (tt_isa::l1::PROGRAM_CACHE.len() / 2 / 4) as usize - 16;
    let p = |n: usize| Arc::new([vec![tt_isa::sfpu::nop(); words - n], Vec::new(), Vec::new()]);
    let (_, init) = crate::matmul::MatmulSemaphores::alone();
    let steps = (0..3)
        .map(|n| Step::Kernel {
            roles: p(n),
            init: init.clone(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        })
        .collect();
    let segs = control_segments(steps);
    assert_eq!(
        segs.iter().map(|s| s.kernels.len()).collect::<Vec<_>>(),
        [2, 1]
    );
    assert!(segs
        .iter()
        .all(|s| s.resident_bytes <= tt_isa::l1::PROGRAM_CACHE.len()));
}

#[test]
fn a_long_list_spills_into_the_next_at_the_limit() {
    let n = LIST_MAX as usize + 3;
    let segs = control_segments(vec![list(n, 1)]);
    assert_eq!(
        segs.iter().map(|s| s.entries.len()).collect::<Vec<_>>(),
        [LIST_MAX as usize, 3]
    );
    assert!(control_segments(vec![list(0, 1)]).is_empty());
}

/// A wedged tile is passed over for the next healthy one, and the search
/// stops once enough are found -- a wedged tile after that is never probed.
#[test]
fn wedged_tiles_are_skipped_for_the_next_healthy_one() {
    let wedged = [2, 5];
    let mut probed = Vec::new();
    let (good, bad) = healthy_tiles(&[1, 2, 3, 4, 5, 6], 3, |t| {
        probed.push(t);
        Ok::<_, ()>(!wedged.contains(&t))
    })
    .unwrap();
    assert_eq!(good, [1, 3, 4]);
    assert_eq!(bad, [2]);
    assert_eq!(probed, [1, 2, 3, 4], "5 is never reached");
    // Too few healthy: every candidate tried, the caller reports the gap.
    let (good, bad) = healthy_tiles(&[2, 5, 7], 2, |t| Ok::<_, ()>(!wedged.contains(&t))).unwrap();
    assert_eq!((good, bad), (vec![7], vec![2, 5]));
    // Any other failure ends the search.
    assert_eq!(
        healthy_tiles(&[1, 2], 2, |t| if t == 1 { Err("io") } else { Ok(true) }),
        Err("io")
    );
}

/// Both errors say the tile, that software cannot clear it, and what does.
#[test]
fn a_wedged_tile_says_what_clears_it() {
    let e = RunError::Wedged {
        tile: (1, 2),
        roles: vec![tt_isa::tensix::Core::T1],
    };
    let text = e.to_string();
    assert!(text.contains("tile (1,2) is wedged"), "{text}");
    assert!(text.contains("T1") && text.contains("tt-smi -r"), "{text}");
    let e = SessionError::TooFewHealthy {
        asked: 4,
        healthy: 3,
        wedged: vec![(1, 2)],
    };
    let text = e.to_string();
    assert!(
        text.contains("only 3") && text.contains("(1, 2)") && text.contains("tt-smi -r"),
        "{text}"
    );
}
