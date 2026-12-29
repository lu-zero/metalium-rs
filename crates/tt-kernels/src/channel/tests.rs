use super::*;

#[test]
fn a_local_credit_is_the_streams_cb_entry_and_passes_its_ownership_rule() {
    for stream in [Stream::Input, Stream::Output, Stream::Transfer] {
        for depth in [1u16, 2, MAX_DEPTH] {
            let channel = Channel::local(3, stream, depth);
            let rule = tt_isa::dataflow::Channel::of(stream, depth).unwrap();
            for action in [Action::Reserve, Action::Push, Action::Wait, Action::Pop] {
                let entry = channel.credit(action);
                assert_eq!(
                    entry,
                    [
                        tt_isa::dm::op::CB,
                        stream.word(),
                        action.word(),
                        depth as u32,
                        0,
                        0,
                        0,
                        0
                    ]
                );
                let owner = match action {
                    Action::Reserve | Action::Push => channel.producer.endpoint,
                    Action::Wait | Action::Pop => channel.consumers[0].endpoint,
                };
                assert!(rule.permits(owner, action), "{stream:?} {action:?}");
            }
            assert_eq!(channel.counters(), Some(stream.address()));
        }
    }
}

#[test]
#[should_panic(expected = "depth 0")]
fn a_local_channel_holds_a_page() {
    Channel::local(0, Stream::Input, 0);
}

#[test]
fn a_cross_core_credit_word_is_planned_alone_in_its_sixteen_bytes() {
    use crate::l1::{Kind as Buffer, Requirements};
    let remote = Channel {
        producer: End {
            unit: 0,
            endpoint: Endpoint::Writer,
            tokens: 1,
        },
        consumers: vec![End {
            unit: 1,
            endpoint: Endpoint::Reader,
            tokens: 1,
        }],
        depth: 2,
        initial: 0,
        page: Page::Tiles {
            format: TileFormat::BF16,
            tiles: 4,
        },
        kind: Kind::Remote,
    };
    let mut requirements = Requirements::new(1);
    let odd = requirements.scratch("odd", 4, 4, 0..1);
    let data = requirements.channel("received", &remote, 0..1);
    let freed = requirements.channel("freed", &remote, 0..1);
    requirements.channel("input", &Channel::local(0, Stream::Input, 2), 0..1);
    let arena = tt_isa::l1::DATA;
    let plan = requirements.plan(arena).unwrap();
    crate::l1::check(&requirements, &plan, arena).unwrap();
    for word in [data, freed] {
        assert_eq!(plan.addr(word) % 16, 0);
    }
    assert!(plan.addr(data).abs_diff(plan.addr(freed)) >= 16);
    assert!(plan.addr(odd).abs_diff(plan.addr(data)) >= 4);
    let kinds: Vec<Buffer> = requirements.buffers().iter().map(|b| b.kind).collect();
    assert_eq!(
        kinds[1..],
        [Buffer::Credit, Buffer::Credit, Buffer::Counters]
    );
    assert_eq!(requirements.buffers()[3].bytes, 8);
    // A credit word sharing its 16 bytes, or counters of another size, are refused.
    for (bytes, align, kind) in [
        (4, 4, Buffer::Credit),
        (16, 4, Buffer::Credit),
        (4, 4, Buffer::Counters),
    ] {
        let mut bad = Requirements::new(1);
        bad.buffer(crate::l1::BufferSpec {
            name: "bad",
            bytes,
            align,
            live: 0..1,
            kind,
        });
        assert!(bad.plan(arena).is_err(), "{bytes} {align} {kind:?}");
    }
}

fn ring(consumers: Vec<(u8, u8)>, slots: Slots) -> Ring {
    Ring {
        producer: (1, 2),
        consumers,
        depth: 2,
        page_bytes: 20 * 1024,
        slots,
        received: tt_isa::l1::DATA.base as u32,
        freed: tt_isa::l1::DATA.base as u32 + 16,
    }
}

fn rings() -> [Ring; 3] {
    let base = tt_isa::l1::DATA.base as u32 + 0x1000;
    [
        ring(vec![(3, 4)], Slots::L1 { base }),
        ring(vec![(3, 4), (4, 4), (3, 5), (4, 5)], Slots::L1 { base }),
        ring(
            vec![(3, 4)],
            Slots::Gddr {
                channel: 2,
                port: 1,
                offset: 0x40_0000,
            },
        ),
    ]
}

/// Five pages over a depth-2 ring: what the producer's NC sends, entry by entry.
fn producer_list(r: &Ring) -> Vec<[u32; 8]> {
    let from = tt_isa::l1::DATA.base as u32 + 0x2_0000;
    (0..5)
        .flat_map(|page| r.send(page, from).unwrap())
        .collect()
}

#[test]
fn a_ring_lowers_to_entries_its_movers_run_and_its_protocol_admits() {
    use tt_isa::dm::{op, Entry, Mover};
    for r in rings() {
        let list = producer_list(&r);
        r.check_send(&list).unwrap();
        for e in &list {
            assert!(Mover::NC.permits(e[0]), "{e:x?}");
            assert!(Entry::decode(u32::MAX, *e).is_ok(), "{e:x?}");
        }
        let consumers = r.consumers.len();
        // A page of 20 KiB is two requests; each consumer credited once a page; from the
        // third page on, a wait for the first lap's frees, counted over every consumer.
        let waits: Vec<u32> = list
            .iter()
            .filter(|e| e[0] == op::WAIT_CREDIT)
            .map(|e| e[2])
            .collect();
        assert_eq!(
            waits,
            [1, 2, 3].map(|freed| freed * consumers as u32),
            "{:?}",
            r.slots
        );
        assert_eq!(
            list.iter().filter(|e| e[0] == op::CREDIT).count(),
            5 * consumers
        );
        let data = list
            .iter()
            .filter(|e| matches!(e[0], op::WRITE | op::WRITE_L1 | op::WRITE_L1_MCAST));
        assert_eq!(data.count(), 10);
        // The consumer's side: waits for page k at k + 1, and frees to the producer.
        assert_eq!(
            r.receive(4),
            [op::WAIT_CREDIT, r.received, 5, 0, 0, 0, 0, 0]
        );
        assert_eq!(r.free(), [op::CREDIT, 1, 2, r.freed, 1, 0, 0, 0]);
        assert!(Mover::B.permits(r.receive(0)[0]) && Mover::B.permits(r.free()[0]));
    }
    let gddr = &rings()[2];
    let fetch = gddr.fetch(3, 0x4_0000).unwrap();
    assert_eq!(fetch[0], gddr.receive(3));
    assert_eq!(
        fetch[1][..6],
        [op::READ, 2, 1, gddr.slot(3), 0x4_0000, 16384]
    );
    assert!(rings()[0].fetch(0, 0x4_0000).is_err());
}

/// A one-consumer ring's pages sent in batches ([`Ring::send_batch`]): one wait, every page's
/// writes, one credit of the batch. Admitted mixed with single pages; a batch with a later
/// page's request missing, or without its wait, is refused; a broadcast ring takes no batch.
#[test]
fn a_batch_of_pages_is_one_wait_and_one_credit() {
    use tt_isa::dm::op;
    let from = tt_isa::l1::DATA.base as u32 + 0x2_0000;
    for r in [&rings()[0], &rings()[2]] {
        let mut list = r.send(0, from).unwrap();
        list.extend(r.send_batch(1, 2, from).unwrap());
        list.extend(r.send_batch(3, 2, from).unwrap());
        list.extend(r.send(5, from).unwrap());
        r.check_send(&list).unwrap();
        let batch = r.send_batch(3, 2, from).unwrap();
        assert_eq!(batch.iter().filter(|e| e[0] == op::CREDIT).count(), 1);
        assert_eq!(batch.iter().filter(|e| e[0] == op::WAIT_CREDIT).count(), 1);
        assert_eq!(batch.last().unwrap()[4], 2);
        // A later page's request missing: refused by that page.
        let mut short = r.send_batch(0, 2, from).unwrap();
        let second = short
            .iter()
            .rposition(|e| e[0] == op::WRITE_L1 || e[0] == op::WRITE)
            .unwrap();
        short.remove(second);
        assert!(matches!(
            r.check_send(&short),
            Err(ChannelError::Unwritten { page: 1, .. })
        ));
        // A batch into slots not yet freed: its wait dropped.
        let mut eager = list.clone();
        let wait = eager.iter().position(|e| e[0] == op::WAIT_CREDIT).unwrap();
        eager.remove(wait);
        assert!(r.check_send(&eager).is_err());
    }
    assert!(rings()[1].send_batch(0, 2, from).is_err());
    assert!(rings()[0].send_batch(0, 3, from).is_err());
}

/// The planted faults the protocol check exists for: each one, in each kind of ring, is
/// refused by name.
#[test]
fn a_producer_that_breaks_the_protocol_is_refused() {
    use tt_isa::dm::op;
    for r in rings() {
        let good = producer_list(&r);
        let at = |kind: u32, nth: usize| {
            good.iter()
                .enumerate()
                .filter(|(_, e)| e[0] == kind)
                .nth(nth)
                .unwrap()
                .0
        };
        let data = good[1][0];
        // A write after its page's credit: page 0's first write moved past its credit.
        let mut late = good.clone();
        let write = late.remove(at(data, 0));
        late.insert(at(op::CREDIT, r.consumers.len() - 1), write);
        assert!(
            matches!(
                r.check_send(&late),
                Err(ChannelError::Unwritten { page: 0, .. })
                    | Err(ChannelError::WriteAfterCredit { page: 0, .. })
            ),
            "{:?}",
            r.check_send(&late)
        );
        // Page 0 written again once credited, before it is freed.
        let mut again = good.clone();
        again.insert(at(op::CREDIT, r.consumers.len() - 1) + 1, good[0]);
        assert_eq!(
            r.check_send(&again),
            Err(ChannelError::WriteAfterCredit {
                page: 0,
                entry: at(op::CREDIT, r.consumers.len() - 1) + 1
            })
        );
        // The second lap without waiting for the first's frees.
        let mut eager = good.clone();
        eager.remove(at(op::WAIT_CREDIT, 0));
        assert!(matches!(
            r.check_send(&eager),
            Err(ChannelError::NotFreed { page: 2, .. })
        ));
        // A wait for one free too few.
        let mut short = good.clone();
        short[at(op::WAIT_CREDIT, 0)][2] -= 1;
        assert!(matches!(
            r.check_send(&short),
            Err(ChannelError::NotFreed { page: 2, .. })
        ));
        // A page credited with a request's bytes missing.
        let mut dropped = good.clone();
        dropped.remove(at(data, 1));
        assert!(matches!(
            r.check_send(&dropped),
            Err(ChannelError::Unwritten { page: 0, .. })
        ));
        // A write into the wrong slot.
        let mut stray = good.clone();
        stray[at(data, 0)][3] += r.page_bytes;
        assert!(r.check_send(&stray).is_err());
    }
}

#[test]
fn a_ring_that_cannot_be_lowered_is_refused() {
    let base = tt_isa::l1::DATA.base as u32;
    let mut r = ring(vec![(3, 4), (5, 4)], Slots::L1 { base });
    assert!(
        matches!(r.send(0, base), Err(ChannelError::Invalid(_))),
        "not a rectangle"
    );
    r.consumers = vec![(1, 2), (2, 2)];
    assert!(r.send(0, base).is_err(), "the sender inside its multicast");
    r.consumers = vec![(3, 4)];
    r.depth = 0;
    assert!(r.send(0, base).is_err());
    r.depth = 2;
    r.page_bytes = 24;
    assert!(r.send(0, base).is_err());
}

fn edge(from: (usize, Endpoint, u32), to: (usize, Endpoint, u32), depth: u16) -> Channel {
    let end = |(unit, endpoint, tokens)| End {
        unit,
        endpoint,
        tokens,
    };
    Channel {
        producer: end(from),
        consumers: vec![end(to)],
        depth,
        initial: 0,
        page: Page::Batch,
        kind: Kind::Remote,
    }
}

#[test]
fn a_double_buffered_pipeline_across_two_units_is_scheduled() {
    use Endpoint::*;
    // Unit 0 reads, unpacks, packs and hands its writer's pages to unit 1's reader.
    let graph = Graph::new(vec![
        Channel::local(0, Stream::Input, 2),
        edge((0, Unpack, 1), (0, Pack, 1), 1),
        Channel::local(0, Stream::Output, 2),
        edge((0, Writer, 1), (1, Reader, 1), 2),
        Channel::local(1, Stream::Input, 2),
    ]);
    let schedule = graph.check().unwrap();
    assert_eq!(schedule.processes.len(), 6);
    assert!(schedule.firings.iter().all(|&q| q == 1));
}

/// A chain's partial, packed by one firing for the next one's unpack: a cycle that runs only
/// from its one initial page; without it, nothing fires. More initial pages than room is
/// refused.
#[test]
fn a_chain_runs_from_its_initial_page_and_deadlocks_without_it() {
    use Endpoint::*;
    let chain = |initial| {
        let mut partial = edge((0, Pack, 1), (0, Unpack, 1), 1);
        partial.kind = Kind::Roles;
        partial.initial = initial;
        let mut batch = edge((0, Unpack, 1), (0, Pack, 1), 1);
        batch.kind = Kind::Roles;
        Graph::new(vec![
            Channel::local(0, Stream::Input, 2),
            batch,
            partial,
            Channel::local(0, Stream::Output, 2),
        ])
    };
    assert!(chain(1).check().is_ok());
    assert!(matches!(
        chain(0).check(),
        Err(ChannelError::Deadlock { .. })
    ));
    assert!(matches!(chain(2).check(), Err(ChannelError::Invalid(_))));
}

#[test]
fn rates_give_each_process_its_firings() {
    use Endpoint::*;
    // A reader making two pages a firing, an unpacker taking one, a packer three to a writer
    // taking two.
    let graph = Graph::new(vec![
        edge((0, Reader, 2), (0, Unpack, 1), 2),
        edge((0, Unpack, 3), (0, Pack, 2), 6),
    ]);
    let schedule = graph.check().unwrap();
    let q = |p| schedule.firings[schedule.processes.iter().position(|&x| x == p).unwrap()];
    // The least firings: two pages unpacked a read, three packed every two unpacks.
    assert_eq!([q((0, Reader)), q((0, Unpack)), q((0, Pack))], [1, 2, 3]);
}

#[test]
fn unbalanced_rates_are_refused() {
    use Endpoint::*;
    // Two paths from the reader to the writer that disagree on how often the writer fires.
    let graph = Graph::new(vec![
        edge((0, Reader, 1), (0, Unpack, 1), 2),
        edge((0, Unpack, 1), (0, Writer, 1), 2),
        edge((0, Reader, 1), (0, Writer, 2), 2),
    ]);
    // Which channel shows it depends on the order the rates are spread in.
    assert!(matches!(
        graph.check(),
        Err(ChannelError::Unbalanced { .. })
    ));
}

#[test]
fn a_cycle_without_initial_tokens_is_refused() {
    use Endpoint::*;
    // Unit 0's writer feeds unit 1's, which feeds unit 0's back: each waits for the other's
    // first page.
    let graph = Graph::new(vec![
        edge((0, Writer, 1), (1, Writer, 1), 2),
        edge((1, Writer, 1), (0, Writer, 1), 2),
    ]);
    assert!(matches!(
        graph.check(),
        Err(ChannelError::Deadlock { blocked }) if blocked.len() == 2
    ));
}

#[test]
fn a_channel_shallower_than_a_firing_is_refused_and_one_deep_enough_is_not() {
    use Endpoint::*;
    let pages = |depth| Graph::new(vec![edge((0, Writer, 2), (1, Reader, 1), depth)]);
    assert_eq!(
        pages(1).check(),
        Err(ChannelError::Deadlock {
            blocked: vec![(0, Writer), (1, Reader)]
        })
    );
    assert_eq!(pages(2).check().unwrap().firings, [1, 2]);
}

#[test]
fn a_traces_worth_of_runs_checks_in_linear_time() {
    use Endpoint::*;
    // The shape of a trace's runs as per-edge credits (H4's edge credits, since deleted): each of
    // 120 units' 1,000 runs a process, in order on its unit, and a credit from each run to the
    // next unit's next run. Checked by scanning every edge
    // for every process this took hours (Qwen3.5's prefill chunk).
    let (units, runs) = (120, 1000);
    let id = |u: usize, r: usize| u * runs + r;
    let mut channels = Vec::new();
    for u in 0..units {
        for r in 0..runs - 1 {
            channels.push(edge((id(u, r), Writer, 1), (id(u, r + 1), Writer, 1), 1));
            channels.push(edge(
                (id(u, r), Writer, 1),
                (id((u + 1) % units, r + 1), Writer, 1),
                1,
            ));
        }
    }
    let schedule = Graph::new(channels.clone()).check().unwrap();
    assert_eq!(schedule.firings.len(), units * runs);
    assert!(schedule.firings.iter().all(|&f| f == 1));
    // One credit back from a unit's last run to its first deadlocks the lot.
    channels.push(edge((id(7, runs - 1), Writer, 1), (id(7, 0), Writer, 1), 1));
    assert!(matches!(
        Graph::new(channels).check(),
        Err(ChannelError::Deadlock { blocked }) if blocked.len() > runs
    ));
}

#[test]
fn a_page_of_tiles_takes_their_slots() {
    let page = Page::Tiles {
        format: TileFormat::BFP8,
        tiles: 3,
    };
    assert_eq!(page.bytes(), Some(3 * TileFormat::BFP8.slot_bytes()));
    assert_eq!(Page::Batch.bytes(), None);
}
