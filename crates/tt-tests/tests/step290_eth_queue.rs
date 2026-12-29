//! The Ethernet layer (`docs/guide/multi-card.md`), dual-chip simulator: the E1
//! mover's queue mode (`tt_isa::eth::mover::queue`), card-to-card transfers the
//! device starts with no host write per transfer.
//!
//! What it shows:
//! * a loaded list moves only what its doorbell allows, in order, and its
//!   receiver signals each transfer once, after the data (negative control: an
//!   unrung transfer leaves its destination's sentinel and the signal alone);
//! * GDDR to GDDR across the cards;
//! * a ping-pong of E1s, each the other's doorbell, with no host write after
//!   the first ring (F2's hop, `silicon_bench_eth_hop`);
//! * a two-card exchange over the two links, each direction rung through a
//!   Tensix credit word that E1 reads over the NoC and signalled into the other
//!   card's Tensix credit word -- the gather a trace's `CREDIT` and
//!   `WAIT_CREDIT` entries will drive;
//! * what the host refuses before a list is loaded;
//! * window mode (`queue::WINDOW`): several transfers under way at once, in
//!   the order and with the signals of one at a time.
//!
//! The silicon twin, with timing, is `silicon_bench_eth_hop`.

#![cfg(not(feature = "silicon"))]

use tt_device::{tlb::WindowKind, Device, Window};
use tt_isa::eth::mover::queue;
use tt_isa::eth::{mover, Ethernet};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::link::{
    park_quiesced, vectored_bytes, Dest, Dir, Doorbell, Entry, Link, LinkError, Mover, Piece,
    Signal, Source, Transfer,
};
use tt_ttsim::{fork_scope, Simulator};

type Dev<'a> = Device<tt_ttsim::LibTtsim<'a>>;

/// `bh_x2`'s two links, `(chip 0 x, chip 1 x)`, as `step13_ethernet` measured them.
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

fn link(i: usize) -> Link {
    let t = |x| Ethernet::FULL.tile(x).unwrap();
    Link {
        a: t(LINKS[i].0),
        b: t(LINKS[i].1),
    }
}

fn tensix(x: u8, y: u8) -> NocCoord<Noc0> {
    assert!(tt_isa::noc::grid::is_tensix_geometry(x, y));
    NocCoord::new(x, y).unwrap()
}

/// A credit word (`tt_isa::dm::credit_addr`).
const CREDIT: u32 = tt_isa::dm::CREDITS as u32;

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(29).wrapping_add(seed))
        .collect()
}

#[track_caller]
fn in_two_chips(f: impl FnOnce(&mut Dev<'_>, &Window, &mut Dev<'_>, &Window)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let mut ts = sim.transports().into_iter();
        let mut a = Device::open(ts.next().unwrap()).unwrap();
        let mut b = Device::open(ts.next().unwrap()).unwrap();
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        f(&mut a, &wa, &mut b, &wb);
    }) {
        panic!("{e}");
    }
}

fn read(d: &mut Dev<'_>, w: &Window, c: NocCoord<Noc0>, addr: u64, len: usize) -> Vec<u8> {
    let mut got = vec![0u8; len];
    d.read(w, c, addr, &mut got).unwrap();
    got
}

#[test]
fn a_queue_moves_what_its_doorbell_allows_in_order_and_signals_each_after_its_data() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        const LEN: usize = 4096;
        let data: Vec<Vec<u8>> = (0..3).map(|i| pattern(LEN, 0x10 + i as u8)).collect();
        for (i, d) in data.iter().enumerate() {
            a.write_fenced(wa, src, 0x8_0000 + (i * LEN) as u64, d)
                .unwrap();
        }
        b.write_fenced(wb, dst, 0x9_0000, &vec![0xEE; 3 * LEN])
            .unwrap();
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let list: Vec<Transfer> = (0..3)
            .map(|i| Transfer {
                src: Source::Tensix(src, 0x8_0000 + (i * LEN) as u32),
                dst: Dest::Tensix(dst, 0x9_0000 + (i * LEN) as u32),
                len: LEN as u32,
                signal: Signal::Tensix(sink, CREDIT),
            })
            .collect();
        m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &list, 0)
            .unwrap();

        // Loaded, not rung: nothing moves.
        a.tick(300_000);
        assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 0);
        assert!(read(b, wb, dst, 0x9_0000, 3 * LEN)
            .iter()
            .all(|&v| v == 0xEE));
        assert_eq!(b.read32(wb, sink, u64::from(CREDIT)).unwrap(), 0);

        // One ring, one transfer: the second and third keep their sentinels
        // however long the mover runs.
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        a.tick(300_000);
        assert_eq!(read(b, wb, dst, 0x9_0000, LEN), data[0]);
        assert!(read(b, wb, dst, 0x9_0000 + LEN as u64, 2 * LEN)
            .iter()
            .all(|&v| v == 0xEE));
        assert_eq!(b.read32(wb, sink, u64::from(CREDIT)).unwrap(), 1);
        assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 1);

        // The rest.
        m.ring(a, wa, Dir::AToB, 3).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 3)
            .unwrap();
        for (i, d) in data.iter().enumerate() {
            assert_eq!(
                &read(b, wb, dst, 0x9_0000 + (i * LEN) as u64, LEN),
                d,
                "{i}"
            );
        }
        a.tick(300_000);
        assert_eq!(
            b.read32(wb, sink, u64::from(CREDIT)).unwrap(),
            3,
            "one signal a transfer"
        );
        assert_eq!(
            b.read32(wb, link(0).b.coord(), mover::queue::SIGNALLED)
                .unwrap(),
            3
        );
        // The list wraps: transfer 4 is entry 0 again.
        a.write_fenced(wa, src, 0x8_0000, &data[2]).unwrap();
        m.ring(a, wa, Dir::AToB, 4).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 4)
            .unwrap();
        assert_eq!(read(b, wb, dst, 0x9_0000, LEN), data[2]);
        assert_eq!(a.read32(wa, link(0).a.coord(), mover::ERROR).unwrap(), 0);
        assert_eq!(b.read32(wb, link(0).b.coord(), mover::ERROR).unwrap(), 0);
    });
}

#[test]
fn gddr_to_gddr_across_the_cards() {
    in_two_chips(|a, wa, b, wb| {
        let sink = tensix(2, 3);
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        const LEN: u64 = 16 * 1024;
        let from = ga.channel(1).unwrap().range(0x10_0000, LEN).unwrap();
        let to = gb.channel(6).unwrap().range(0x20_0000, LEN).unwrap();
        let data = pattern(LEN as usize, 0x5A);
        a.dram_write(wa, from, &data).unwrap();
        b.dram_write(wb, to, &vec![0xEE; LEN as usize]).unwrap();
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let list = [Transfer {
            src: Source::Dram(from),
            dst: Dest::Dram(to),
            len: LEN as u32,
            signal: Signal::Tensix(sink, CREDIT),
        }];
        m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &list, 0)
            .unwrap();
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        let mut got = vec![0u8; LEN as usize];
        b.dram_read(wb, to, &mut got).unwrap();
        assert!(got == data);
    });
}

/// F2's hop: two E1s, each the other's doorbell, `N` round trips with no host
/// write after the first ring. Card 1 sends back what it received, so card
/// 0's destination ends as the source it started from.
#[test]
fn an_e1_ping_pong_needs_no_host_after_the_first_ring() {
    in_two_chips(|a, wa, b, wb| {
        const N: u32 = 8;
        const LEN: usize = 8192;
        let (ta, tb) = (tensix(3, 4), tensix(6, 7));
        let data = pattern(LEN, 0x33);
        a.write_fenced(wa, ta, 0x8_0000, &data).unwrap();
        a.write_fenced(wa, ta, 0x9_0000, &vec![0xEE; LEN]).unwrap();
        b.write_fenced(wb, tb, 0x8_0000, &vec![0xEE; LEN]).unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let there = Transfer {
            src: Source::Tensix(ta, 0x8_0000),
            dst: Dest::Tensix(tb, 0x8_0000),
            len: LEN as u32,
            signal: Signal::PartnerReady,
        };
        let back = Transfer {
            src: Source::Tensix(tb, 0x8_0000),
            dst: Dest::Tensix(ta, 0x9_0000),
            len: LEN as u32,
            signal: Signal::PartnerReady,
        };
        m.load_queue(b, wb, Dir::BToA, Doorbell::Ready, &[back], N)
            .unwrap();
        m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &[there], N)
            .unwrap();
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        // Card 0's doorbell: its ring, plus one for each of card 1's sends.
        let ready = m
            .wait_word(
                a,
                wa,
                link(0).a,
                link(0).a.coord(),
                mover::queue::READY,
                N + 1,
            )
            .unwrap();
        a.tick(300_000);
        assert_eq!(ready, N + 1);
        assert_eq!(
            m.queue_issued(a, wa, Dir::AToB).unwrap(),
            N,
            "card 0 stops at its limit"
        );
        assert_eq!(m.queue_issued(b, wb, Dir::BToA).unwrap(), N);
        assert_eq!(
            a.read32(wa, link(0).a.coord(), mover::queue::READY)
                .unwrap(),
            N + 1
        );
        assert_eq!(
            read(a, wa, ta, 0x9_0000, LEN),
            data,
            "the round trip is the identity"
        );
    });
}

/// The small-request meter's chain (`silicon_bench_eth_hop::ping_pong_pieces`): a ping-pong
/// whose transfers are 32-byte pieces 1 KiB apart (one vectored entry each way, signalled
/// `PartnerReady`) runs `N` round trips with no host write after the first ring, every piece
/// back where it started and every gap between the pieces untouched.
#[test]
fn a_ping_pong_of_strided_pieces_round_trips() {
    in_two_chips(|a, wa, b, wb| {
        const N: u32 = 4;
        const PIECES: u32 = 64;
        const LEN: u32 = 32;
        const STRIDE: u32 = 1024;
        let span = (PIECES * STRIDE) as usize;
        let (ta, tb) = (tensix(3, 4), tensix(6, 7));
        let data = pattern(span, 0x5A);
        a.write_fenced(wa, ta, 0x8_0000, &data).unwrap();
        a.write_fenced(wa, ta, 0x10_0000, &vec![0xEE; span])
            .unwrap();
        b.write_fenced(wb, tb, 0x10_0000, &vec![0xEE; span])
            .unwrap();
        let entry = |src: (NocCoord<Noc0>, u32), dst: (NocCoord<Noc0>, u32)| Entry::Pieces {
            pieces: (0..PIECES)
                .map(|i| Piece {
                    src: Source::Tensix(src.0, src.1 + i * STRIDE),
                    dst: Dest::Tensix(dst.0, dst.1 + i * STRIDE),
                    len: LEN,
                })
                .collect(),
            signal: Signal::PartnerReady,
        };
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        m.load_entries(
            b,
            wb,
            Dir::BToA,
            Doorbell::Ready,
            &[entry((tb, 0x10_0000), (ta, 0x10_0000))],
            N,
        )
        .unwrap();
        m.load_entries(
            a,
            wa,
            Dir::AToB,
            Doorbell::Ready,
            &[entry((ta, 0x8_0000), (tb, 0x10_0000))],
            N,
        )
        .unwrap();
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        let ready = m
            .wait_word(
                a,
                wa,
                link(0).a,
                link(0).a.coord(),
                mover::queue::READY,
                N + 1,
            )
            .unwrap();
        a.tick(300_000);
        assert_eq!(ready, N + 1);
        assert_eq!(m.queue_issued(b, wb, Dir::BToA).unwrap(), N);
        let got = read(a, wa, ta, 0x10_0000, span);
        for i in 0..PIECES as usize {
            let at = i * STRIDE as usize;
            assert_eq!(
                got[at..at + LEN as usize],
                data[at..at + LEN as usize],
                "piece {i}"
            );
            assert!(
                got[at + LEN as usize..at + STRIDE as usize]
                    .iter()
                    .all(|&v| v == 0xEE),
                "the gap after piece {i} written"
            );
        }
    });
}

/// The same chain over both links, each E1 only sending or only receiving:
/// card 0's arrivals ring the other link's E1 on card 1 (`Signal::Ethernet`,
/// NoC #0 only: ttsim runs no base firmware, so NoC #0 is allowed here).
#[test]
fn a_ping_pong_over_both_links() {
    in_two_chips(|a, wa, b, wb| {
        const N: u32 = 6;
        const LEN: usize = 4096;
        let (ta, tb) = (tensix(3, 4), tensix(6, 7));
        let data = pattern(LEN, 0x71);
        a.write_fenced(wa, ta, 0x8_0000, &data).unwrap();
        a.write_fenced(wa, ta, 0x9_0000, &vec![0xEE; LEN]).unwrap();
        let mut out =
            Mover::start_on(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, Niu::Noc0).unwrap();
        let mut home =
            Mover::start_on(a, wa, b, wb, link(1), tt_firmware_images::ETH_E1, Niu::Noc0).unwrap();
        out.load_queue(
            a,
            wa,
            Dir::AToB,
            Doorbell::Ready,
            &[Transfer {
                src: Source::Tensix(ta, 0x8_0000),
                dst: Dest::Tensix(tb, 0x8_0000),
                len: LEN as u32,
                signal: Signal::Ethernet(link(1).b),
            }],
            N,
        )
        .unwrap();
        home.load_queue(
            b,
            wb,
            Dir::BToA,
            Doorbell::Ready,
            &[Transfer {
                src: Source::Tensix(tb, 0x8_0000),
                dst: Dest::Tensix(ta, 0x9_0000),
                len: LEN as u32,
                signal: Signal::Ethernet(link(0).a),
            }],
            N,
        )
        .unwrap();
        out.ring(a, wa, Dir::AToB, 1).unwrap();
        out.wait_word(
            a,
            wa,
            link(0).a,
            link(0).a.coord(),
            mover::queue::READY,
            N + 1,
        )
        .unwrap();
        assert_eq!(home.queue_issued(b, wb, Dir::BToA).unwrap(), N);
        assert_eq!(read(a, wa, ta, 0x9_0000, LEN), data);
    });
}

/// A two-card all-gather of a tensor's halves, the way a split step joins:
/// each card's producer rings its link's E1 through a Tensix credit word
/// (here the host stands in for the producer's `CREDIT`), E1 reads it over the
/// NoC, and the receiver signals the other card's Tensix credit word (a
/// consumer's `WAIT_CREDIT`). Three rounds, fresh halves each.
#[test]
fn a_two_card_exchange_rung_and_signalled_through_tensix_credit_words() {
    in_two_chips(|a, wa, b, wb| {
        const HALF: usize = 4096;
        // Each card's tensor at 0x8_0000: half 0 then half 1. Card 0
        // produces half 0, card 1 half 1.
        let (ta, tb) = (tensix(3, 4), tensix(6, 7));
        let (bell_a, bell_b) = (tensix(4, 5), tensix(5, 6));
        let clear = |d: &mut Dev<'_>, w: &Window, t, bell| {
            d.write_fenced(w, t, 0x8_0000, &vec![0xEE; 2 * HALF])
                .unwrap();
            d.write_fenced(w, t, u64::from(CREDIT), &[0; 16]).unwrap();
            d.write_fenced(w, bell, u64::from(CREDIT), &[0; 16])
                .unwrap();
        };
        clear(a, wa, ta, bell_a);
        clear(b, wb, tb, bell_b);
        let mut out = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let mut home = Mover::start(a, wa, b, wb, link(1), tt_firmware_images::ETH_E1).unwrap();
        out.load_queue(
            a,
            wa,
            Dir::AToB,
            Doorbell::Tensix(bell_a, CREDIT),
            &[Transfer {
                src: Source::Tensix(ta, 0x8_0000),
                dst: Dest::Tensix(tb, 0x8_0000),
                len: HALF as u32,
                signal: Signal::Tensix(tb, CREDIT),
            }],
            0,
        )
        .unwrap();
        home.load_queue(
            b,
            wb,
            Dir::BToA,
            Doorbell::Tensix(bell_b, CREDIT),
            &[Transfer {
                src: Source::Tensix(tb, 0x8_0000 + HALF as u32),
                dst: Dest::Tensix(ta, 0x8_0000 + HALF as u32),
                len: HALF as u32,
                signal: Signal::Tensix(ta, CREDIT),
            }],
            0,
        )
        .unwrap();
        for round in 1..=3u32 {
            let (h0, h1) = (
                pattern(HALF, round as u8 * 2),
                pattern(HALF, round as u8 * 2 + 1),
            );
            a.write_fenced(wa, ta, 0x8_0000, &h0).unwrap();
            b.write_fenced(wb, tb, 0x8_0000 + HALF as u64, &h1).unwrap();
            // The producers' credits (silicon: a mover's `CREDIT` entry).
            a.write_fenced(wa, bell_a, u64::from(CREDIT), &round.to_le_bytes())
                .unwrap();
            b.write_fenced(wb, bell_b, u64::from(CREDIT), &round.to_le_bytes())
                .unwrap();
            out.wait_word(b, wb, link(0).b, tb, u64::from(CREDIT), round)
                .unwrap();
            home.wait_word(a, wa, link(1).a, ta, u64::from(CREDIT), round)
                .unwrap();
            let whole: Vec<u8> = h0.iter().chain(&h1).copied().collect();
            assert_eq!(
                read(a, wa, ta, 0x8_0000, 2 * HALF),
                whole,
                "card 0, round {round}"
            );
            assert_eq!(
                read(b, wb, tb, 0x8_0000, 2 * HALF),
                whole,
                "card 1, round {round}"
            );
        }
        // Negative control: no fourth ring, no fourth round.
        a.write_fenced(wa, ta, 0x8_0000, &vec![0x11; HALF]).unwrap();
        a.tick(300_000);
        assert_eq!(b.read32(wb, tb, u64::from(CREDIT)).unwrap(), 3);
        assert_ne!(read(b, wb, tb, 0x8_0000, HALF), vec![0x11; HALF]);
    });
}

#[test]
fn what_the_host_refuses_before_a_list_is_loaded() {
    in_two_chips(|a, wa, b, wb| {
        let t = tensix(3, 4);
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let ok = Transfer {
            src: Source::Tensix(t, 0x8_0000),
            dst: Dest::Tensix(t, 0x8_0000),
            len: 256,
            signal: Signal::None,
        };
        let bad = |f: &dyn Fn(&mut Transfer)| {
            let mut x = ok;
            f(&mut x);
            x
        };
        let eth = Ethernet::FULL.tile(2).unwrap().coord();
        for (why, list) in [
            (
                "a signal that is not a credit word",
                vec![bad(&|x| x.signal = Signal::Tensix(t, 0x14))],
            ),
            (
                "a signal to a non-Tensix coordinate",
                vec![bad(&|x| x.signal = Signal::Tensix(eth, CREDIT))],
            ),
            ("an odd length", vec![bad(&|x| x.len = 24)]),
            (
                "an over-long transfer",
                vec![bad(&|x| x.len = mover::MAX_LEN + 16)],
            ),
            (
                "a misaligned source",
                vec![bad(&|x| x.src = Source::Tensix(t, 0x8_0008))],
            ),
            ("an empty list", vec![]),
        ] {
            assert!(
                matches!(
                    m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &list, 0),
                    Err(LinkError::Invalid(_))
                ),
                "{why}"
            );
        }
        assert!(matches!(
            m.load_queue(a, wa, Dir::AToB, Doorbell::Tensix(t, 0x14), &[ok], 0),
            Err(LinkError::Invalid(_))
        ));
        // Nothing refused reached the mover.
        assert_eq!(
            a.read32(wa, link(0).a.coord(), mover::queue::LEN).unwrap(),
            0
        );
        // Loaded; a host-posted send no longer mixes with it.
        m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &[ok], 1)
            .unwrap();
        assert!(matches!(
            m.post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 256),
            Err(LinkError::Invalid(_))
        ));
        // A reload with transfers still to send is refused: rung to 3, held
        // at 1 by the limit.
        m.ring(a, wa, Dir::AToB, 3).unwrap();
        m.wait_word(a, wa, link(0).a, link(0).a.coord(), mover::queue::ISSUED, 1)
            .unwrap();
        assert!(matches!(
            m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &[ok], 0),
            Err(LinkError::Invalid(_))
        ));
        // A doorbell already rung when its list loads sends from it at once:
        // how a chain whose doorbells are its arrival words starts.
        let mut m2 = Mover::start(a, wa, b, wb, link(1), tt_firmware_images::ETH_E1).unwrap();
        let (bell, sink) = (tensix(4, 5), tensix(2, 3));
        a.write_fenced(wa, bell, u64::from(CREDIT), &2u32.to_le_bytes())
            .unwrap();
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let signalled = Transfer {
            signal: Signal::Tensix(sink, CREDIT),
            ..ok
        };
        m2.load_queue(
            a,
            wa,
            Dir::AToB,
            Doorbell::Tensix(bell, CREDIT),
            &[signalled],
            0,
        )
        .unwrap();
        m2.wait_word(b, wb, link(1).b, sink, u64::from(CREDIT), 2)
            .unwrap();
        a.tick(300_000);
        assert_eq!(
            m2.queue_issued(a, wa, Dir::AToB).unwrap(),
            2,
            "two rung, two sent"
        );
    });
}

/// A list reloaded while its end is idle starts at its own first entry, and
/// the doorbell's count runs on across the reload.
#[test]
fn a_reloaded_list_starts_at_its_first_entry_and_the_count_runs_on() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        const LEN: usize = 1024;
        let data: Vec<Vec<u8>> = (0..4).map(|i| pattern(LEN, 0x40 + i as u8)).collect();
        for (i, d) in data.iter().enumerate() {
            a.write_fenced(wa, src, 0x8_0000 + (i * LEN) as u64, d)
                .unwrap();
        }
        b.write_fenced(wb, dst, 0x9_0000, &vec![0xEE; 4 * LEN])
            .unwrap();
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let entry = |i: usize| Transfer {
            src: Source::Tensix(src, 0x8_0000 + (i * LEN) as u32),
            dst: Dest::Tensix(dst, 0x9_0000 + (i * LEN) as u32),
            len: LEN as u32,
            signal: Signal::Tensix(sink, CREDIT),
        };
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        // Three transfers from a list of entries 0 and 1 (0, 1, 0)...
        assert_eq!(
            m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &[entry(0), entry(1)], 0)
                .unwrap(),
            0
        );
        m.ring(a, wa, Dir::AToB, 3).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 3)
            .unwrap();
        // ... then a list of entries 2 and 3: transfer 4 is entry 2, not 3.
        assert_eq!(
            m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &[entry(2), entry(3)], 0)
                .unwrap(),
            3
        );
        m.ring(a, wa, Dir::AToB, 4).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 4)
            .unwrap();
        a.tick(300_000);
        assert_eq!(read(b, wb, dst, 0x9_0000 + 2 * LEN as u64, LEN), data[2]);
        assert!(read(b, wb, dst, 0x9_0000 + 3 * LEN as u64, LEN)
            .iter()
            .all(|&v| v == 0xEE));
        m.ring(a, wa, Dir::AToB, 5).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 5)
            .unwrap();
        assert_eq!(read(b, wb, dst, 0x9_0000 + 3 * LEN as u64, LEN), data[3]);
    });
}

/// A vectored entry: pieces from several GDDR channels and a Tensix tile,
/// gathered into one send and scattered to as many places on the other card,
/// with one signal after all of them. The pieces' sources start at offsets
/// that are not one another's congruence mod 64, so the stage offsets must be
/// placed for each.
#[test]
fn a_vectored_entry_gathers_pieces_into_one_send_and_scatters_them() {
    in_two_chips(|a, wa, b, wb| {
        let (t_src, t_dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        // (source channel, source offset, length, destination channel, destination offset)
        let plan: [(u8, u64, u32, u8, u64); 4] = [
            (0, 0x10_0000, 4096, 7, 0x30_0040),
            (3, 0x10_0040, 2048, 2, 0x30_0000),
            (5, 0x10_1000, 1024, 5, 0x31_0000),
            (6, 0x10_00C0, 64, 0, 0x30_0400),
        ];
        let mut pieces = Vec::new();
        let mut want = Vec::new();
        for (i, &(sc, so, len, dc, dof)) in plan.iter().enumerate() {
            let src = ga.channel(sc).unwrap().range(so, u64::from(len)).unwrap();
            let dst = gb.channel(dc).unwrap().range(dof, u64::from(len)).unwrap();
            let data = pattern(len as usize, 0x60 + i as u8);
            a.dram_write(wa, src, &data).unwrap();
            b.dram_write(wb, dst, &vec![0xEE; len as usize]).unwrap();
            pieces.push(Piece {
                src: Source::Dram(src),
                dst: Dest::Dram(dst),
                len,
            });
            want.push((dst, data));
        }
        let tdata = pattern(512, 0x7F);
        a.write_fenced(wa, t_src, 0x8_0010, &tdata).unwrap();
        b.write_fenced(wb, t_dst, 0x9_0020, &vec![0xEE; 512])
            .unwrap();
        pieces.push(Piece {
            src: Source::Tensix(t_src, 0x8_0010),
            dst: Dest::Tensix(t_dst, 0x9_0020),
            len: 512,
        });
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let entries = [Entry::Pieces {
            pieces,
            signal: Signal::Tensix(sink, CREDIT),
        }];
        m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &entries, 0)
            .unwrap();
        a.tick(300_000);
        for (dst, data) in &want {
            let mut got = vec![0u8; data.len()];
            b.dram_read(wb, *dst, &mut got).unwrap();
            assert!(got.iter().all(|&v| v == 0xEE), "moved before the ring");
        }
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        for (i, (dst, data)) in want.iter().enumerate() {
            let mut got = vec![0u8; data.len()];
            b.dram_read(wb, *dst, &mut got).unwrap();
            assert!(&got == data, "piece {i}");
        }
        assert_eq!(read(b, wb, t_dst, 0x9_0020, 512), tdata, "the Tensix piece");
        a.tick(300_000);
        assert_eq!(
            b.read32(wb, sink, u64::from(CREDIT)).unwrap(),
            1,
            "one signal"
        );
        assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 1, "one transfer");
        // Refused: more than one transfer's worth, and an empty entry.
        let big: Vec<Piece> = (0..40)
            .map(|i| Piece {
                src: Source::Tensix(t_src, 0x8_0000 + i * 4096),
                dst: Dest::Tensix(t_dst, 0x8_0000 + i * 4096),
                len: 4096,
            })
            .collect();
        for e in [
            Entry::Pieces {
                pieces: big,
                signal: Signal::None,
            },
            Entry::Pieces {
                pieces: vec![],
                signal: Signal::None,
            },
        ] {
            assert!(matches!(
                m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &[e], 0),
                Err(LinkError::Invalid(_))
            ));
        }
    });
}

/// A list's entries and pieces share one region (`queue::fits`): one entry of
/// 1,600 pieces, more than the old piece table's 1,024, moves every piece;
/// a list whose pieces would run past the region is refused before it loads
/// (a mesh trace's exchanges, `docs/guide/multi-card.md`).
#[test]
fn a_list_of_many_pieces_runs_and_one_past_the_region_is_refused() {
    in_two_chips(|a, wa, b, wb| {
        let sink = tensix(2, 3);
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        const N: u64 = 1600;
        assert!(N > 1024 && N <= u64::from(queue::PIECES_MAX));
        // Piece `i`: 64 bytes at `i * 128` of the source, packed at `i * 64` of the destination.
        let src = ga.channel(1).unwrap().range(0x20_0000, N * 128).unwrap();
        let dst = gb.channel(6).unwrap().range(0x40_0000, N * 64).unwrap();
        let data = pattern((N * 128) as usize, 0x31);
        a.dram_write(wa, src, &data).unwrap();
        b.dram_write(wb, dst, &vec![0xEE; (N * 64) as usize])
            .unwrap();
        let pieces: Vec<Piece> = (0..N)
            .map(|i| Piece {
                src: Source::Dram(src.channel().range(src.offset() + i * 128, 64).unwrap()),
                dst: Dest::Dram(dst.channel().range(dst.offset() + i * 64, 64).unwrap()),
                len: 64,
            })
            .collect();
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        // Three entries of these pieces are past the region: refused, nothing loaded.
        let three = vec![
            Entry::Pieces {
                pieces: pieces.clone(),
                signal: Signal::None,
            };
            3
        ];
        assert!(!queue::fits(3, 3 * N as u32));
        let refused = m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &three, 0);
        assert!(
            matches!(&refused, Err(LinkError::Invalid(why)) if why.contains("descriptors")),
            "{refused:?}"
        );
        let one = [Entry::Pieces {
            pieces,
            signal: Signal::Tensix(sink, CREDIT),
        }];
        m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &one, 0)
            .unwrap();
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        let mut got = vec![0u8; (N * 64) as usize];
        b.dram_read(wb, dst, &mut got).unwrap();
        for i in 0..N as usize {
            assert_eq!(
                got[i * 64..(i + 1) * 64],
                data[i * 128..i * 128 + 64],
                "piece {i}"
            );
        }
        assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 1, "one transfer");
    });
}

/// How an exchange chain's first round is rung (`silicon_bench_eth_hop`'s
/// `exchange`). Each card's credit word is both its sender's doorbell and the
/// arrival word for the other card's halves.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Start {
    /// Both words set to 1, fenced, before either queue is loaded; never
    /// written by the host again. The fix.
    Preset,
    /// Run `1795962449`'s order, with its race made certain: the queues
    /// loaded at 0, card 0 rung by a host write, and card 1's host write of 1
    /// landing after card 0's first half has arrived and added to it.
    LateHostWrite,
}

/// The bench's exchange chain at `len` bytes a half: `chains` chains of
/// `rounds`, fresh movers on both links. Returns each card's final word, or
/// the first wait that timed out (with the words then).
#[allow(clippy::too_many_arguments)]
fn exchange_chain(
    a: &mut Dev<'_>,
    wa: &Window,
    b: &mut Dev<'_>,
    wb: &Window,
    len: u32,
    rounds: u32,
    chains: u32,
    start: Start,
    niu: Niu,
) -> Result<[u32; 2], (String, [u32; 2])> {
    let (ta, tb) = (tensix(3, 4), tensix(4, 4));
    const DST: u32 = 0x10_0000;
    let (out, home) = (link(0), link(1));
    let (h0, h1) = (
        pattern(len as usize, len as u8 ^ 1),
        pattern(len as usize, len as u8 ^ 2),
    );
    a.write_fenced(wa, ta, u64::from(DST), &h0).unwrap();
    a.write_fenced(wa, ta, u64::from(DST + len), &vec![0xEE; len as usize])
        .unwrap();
    b.write_fenced(wb, tb, u64::from(DST), &vec![0xEE; len as usize])
        .unwrap();
    b.write_fenced(wb, tb, u64::from(DST + len), &h1).unwrap();
    let first = u32::from(start == Start::Preset);
    let mut unit = [0u8; 16];
    unit[..4].copy_from_slice(&first.to_le_bytes());
    a.write_fenced(wa, ta, u64::from(CREDIT), &unit).unwrap();
    b.write_fenced(wb, tb, u64::from(CREDIT), &unit).unwrap();
    let mut mo = Mover::start_on(a, wa, b, wb, out, tt_firmware_images::ETH_E1, niu).unwrap();
    let mut mh = Mover::start_on(a, wa, b, wb, home, tt_firmware_images::ETH_E1, niu).unwrap();
    mo.load_queue(
        a,
        wa,
        Dir::AToB,
        Doorbell::Tensix(ta, CREDIT),
        &[Transfer {
            src: Source::Tensix(ta, DST),
            dst: Dest::Tensix(tb, DST),
            len,
            signal: Signal::Tensix(tb, CREDIT),
        }],
        1,
    )
    .unwrap();
    mh.load_queue(
        b,
        wb,
        Dir::BToA,
        Doorbell::Tensix(tb, CREDIT),
        &[Transfer {
            src: Source::Tensix(tb, DST + len),
            dst: Dest::Tensix(ta, DST + len),
            len,
            signal: Signal::Tensix(ta, CREDIT),
        }],
        1,
    )
    .unwrap();
    if start == Start::LateHostWrite {
        a.write32(wa, ta, u64::from(CREDIT), 1).unwrap();
        let _ = a.read32(wa, ta, u64::from(CREDIT)).unwrap();
        // Card 0's first half lands and adds to card 1's word ...
        mo.wait_word(b, wb, out.b, tb, u64::from(CREDIT), 1)
            .unwrap();
        // ... before the host's write of card 1's round 1 does.
        b.write32(wb, tb, u64::from(CREDIT), 1).unwrap();
    }
    let words = |a: &mut Dev<'_>, b: &mut Dev<'_>| {
        [
            a.read32(wa, ta, u64::from(CREDIT)).unwrap(),
            b.read32(wb, tb, u64::from(CREDIT)).unwrap(),
        ]
    };
    let mut done = 0u32;
    for chain in 0..chains {
        let to = done + rounds;
        mh.set_queue_limit(b, wb, Dir::BToA, to).unwrap();
        mo.set_queue_limit(a, wa, Dir::AToB, to).unwrap();
        if let Err(e) = mo.wait_word(a, wa, home.a, ta, u64::from(CREDIT), to + 1) {
            return Err((format!("chain {chain}, card 0: {e}"), words(a, b)));
        }
        if let Err(e) = mh.wait_word(b, wb, out.b, tb, u64::from(CREDIT), to + 1) {
            return Err((format!("chain {chain}, card 1: {e}"), words(a, b)));
        }
        done = to;
    }
    let whole: Vec<u8> = h0.iter().chain(&h1).copied().collect();
    assert_eq!(
        read(a, wa, ta, u64::from(DST), 2 * len as usize),
        whole,
        "{len} B, card 0"
    );
    assert_eq!(
        read(b, wb, tb, u64::from(DST), 2 * len as usize),
        whole,
        "{len} B, card 1"
    );
    a.tick(300_000);
    let n = done;
    let (s_out, r_out) = (
        Mover::state(a, wa, out.a).unwrap(),
        Mover::state(b, wb, out.b).unwrap(),
    );
    let (r_home, s_home) = (
        Mover::state(a, wa, home.a).unwrap(),
        Mover::state(b, wb, home.b).unwrap(),
    );
    // Each direction's sends number on from its session's random start (`Mover::start_seq`).
    let (s0, s1) = (mo.start_seq(Dir::AToB), mh.start_seq(Dir::BToA));
    let count = mover::seq_count;
    for (who, st, s) in [("out sender", s_out, s0), ("home sender", s_home, s1)] {
        assert_eq!(
            (st.error, st.issued, count(s, st.sent), count(s, st.acked)),
            (0, n, n, n),
            "{len} B, {who}: {st:?}"
        );
    }
    let w = words(a, b);
    for (who, st, word, s) in [
        ("out receiver", r_out, w[1], s0),
        ("home receiver", r_home, w[0], s1),
    ] {
        assert_eq!(
            (st.error, count(s, st.received), st.signalled),
            (0, n, n),
            "{len} B, {who}: {st:?}"
        );
        // Each signal's returned old value one more than the last: none lost.
        assert_eq!(
            (st.anomalies, st.last_old),
            (0, word.wrapping_sub(1)),
            "{len} B, {who}: {st:?}"
        );
    }
    for l in [out, home] {
        a.park_e1(wa, l.a).unwrap();
        b.park_e1(wb, l.b).unwrap();
    }
    Ok(w)
}

/// The hop bench's run in one process, the way `silicon_bench_eth_hop`
/// drives it now: a two-link ping-pong, then the exchange chain at 4, 8, 16 and
/// 64 KiB, fresh movers for each size, both credit words preset before the
/// queues load. Every end's state is checked after each size (no error, every
/// send acknowledged, one signal a transfer) and each word ends one ahead of
/// the rounds.
#[test]
fn the_benchs_exchange_sequence_runs_to_the_end_at_every_size() {
    in_two_chips(|a, wa, b, wb| {
        const ROUNDS: u32 = 60;
        let (ta, tb) = (tensix(3, 4), tensix(4, 4));
        let (out, home) = (link(0), link(1));
        {
            const DST: u32 = 0x10_0000;
            let data = pattern(4096, 9);
            a.write_fenced(wa, ta, 0x8_0000, &data).unwrap();
            let mut mo =
                Mover::start_on(a, wa, b, wb, out, tt_firmware_images::ETH_E1, Niu::Noc0).unwrap();
            let mut mh =
                Mover::start_on(a, wa, b, wb, home, tt_firmware_images::ETH_E1, Niu::Noc0).unwrap();
            mh.load_queue(
                b,
                wb,
                Dir::BToA,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Tensix(tb, DST),
                    dst: Dest::Tensix(ta, DST),
                    len: 4096,
                    signal: Signal::Ethernet(out.a),
                }],
                ROUNDS,
            )
            .unwrap();
            mo.load_queue(
                a,
                wa,
                Dir::AToB,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Tensix(ta, 0x8_0000),
                    dst: Dest::Tensix(tb, DST),
                    len: 4096,
                    signal: Signal::Ethernet(home.b),
                }],
                ROUNDS,
            )
            .unwrap();
            mo.ring(a, wa, Dir::AToB, 1).unwrap();
            mo.wait_word(a, wa, out.a, out.a.coord(), mover::queue::READY, ROUNDS + 1)
                .unwrap();
            assert_eq!(read(a, wa, ta, u64::from(DST), 4096), data);
            for l in [out, home] {
                a.park_e1(wa, l.a).unwrap();
                b.park_e1(wb, l.b).unwrap();
            }
        }
        for len in [4u32 << 10, 8 << 10, 16 << 10, 64 << 10] {
            let w = exchange_chain(a, wa, b, wb, len, ROUNDS, 3, Start::Preset, Niu::Noc1)
                .unwrap_or_else(|(e, w)| panic!("{len} B: {e}, words {w:?}"));
            assert_eq!(
                w,
                [3 * ROUNDS + 1; 2],
                "{len} B: each word one ahead of the rounds"
            );
        }
    });
}

/// Negative control for run `1795962449`'s stall: a host write of a credit
/// word that an E1 has already added to overwrites the addition, and the chain
/// stops with that card's word one short -- the silicon dump's state exactly
/// (card 1's word 1,000 of 1,001, every end idle at its limit, no error).
#[test]
fn a_host_write_after_an_arrival_loses_it_and_stops_the_chain() {
    in_two_chips(|a, wa, b, wb| {
        const ROUNDS: u32 = 20;
        match exchange_chain(
            a,
            wa,
            b,
            wb,
            4096,
            ROUNDS,
            1,
            Start::LateHostWrite,
            Niu::Noc0,
        ) {
            Err((why, words)) => {
                assert!(why.contains("card 1"), "{why}");
                assert_eq!(words, [ROUNDS + 1, ROUNDS], "card 1's word one short");
            }
            Ok(w) => panic!("the late write lost nothing: words {w:?}"),
        }
    });
}

/// `Mover::state` tells a running end from a parked one: a running end's
/// heartbeat moves between two reads, a parked end's does not.
#[test]
fn an_ends_state_tells_running_from_parked() {
    in_two_chips(|a, wa, b, wb| {
        let l = link(0);
        let _m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        let beat = |a: &mut Dev<'_>| Mover::state(a, wa, l.a).unwrap().heartbeat;
        let h0 = beat(a);
        a.tick(100_000);
        assert_ne!(beat(a), h0, "a running end's heartbeat moves");
        a.park_e1(wa, l.a).unwrap();
        let h1 = beat(a);
        a.tick(100_000);
        assert_eq!(beat(a), h1, "a parked end's heartbeat stands");
    });
}

/// The receiver's anomaly count (`queue::ANOMALIES`), negative control: a
/// word pulled back mid-run by someone else makes the next signal's returned
/// old value repeat, which is what a lost increment looks like, and the first
/// pair is kept. Without anything pulling it back, none.
#[test]
fn a_signal_whose_old_value_repeats_is_counted() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        m.load_queue(
            a,
            wa,
            Dir::AToB,
            Doorbell::Ready,
            &[Transfer {
                src: Source::Tensix(src, 0x8_0000),
                dst: Dest::Tensix(dst, 0x9_0000),
                len: 256,
                signal: Signal::Tensix(sink, CREDIT),
            }],
            0,
        )
        .unwrap();
        m.ring(a, wa, Dir::AToB, 5).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 5)
            .unwrap();
        a.tick(300_000);
        let st = Mover::state(b, wb, link(0).b).unwrap();
        assert_eq!((st.anomalies, st.last_old), (0, 4), "{st:?}");
        // Pulled back by one: the next increment returns 4 again.
        b.write_fenced(wb, sink, u64::from(CREDIT), &4u32.to_le_bytes())
            .unwrap();
        m.ring(a, wa, Dir::AToB, 7).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 6)
            .unwrap();
        a.tick(300_000);
        let st = Mover::state(b, wb, link(0).b).unwrap();
        assert_eq!((st.anomalies, st.anomaly), (1, [4, 4]), "{st:?}");
        assert_eq!(st.last_old, 5, "{st:?}");
    });
}

/// `Mover::niu` is silicon-only: ttsim models few of an Ethernet tile's NIU
/// counters and ends the process on a read of the others (counters 3 and 4
/// both, divergence row 106), so the host refuses it there before any read.
#[test]
fn an_ethernet_tiles_niu_is_refused_on_the_simulator() {
    in_two_chips(|a, wa, _b, _wb| {
        assert!(matches!(
            Mover::niu(a, wa, link(0).a),
            Err(LinkError::Invalid(_))
        ));
    });
}

/// The E1s on NoC #1 (`Mover::start_on`, `queue::NOC`), off base firmware's
/// NoC #0 (tt-metal-ethernet-review.md): the bench's exchange chain at 4 and
/// 64 KiB, every end checked, each word one ahead of the rounds -- Tensix
/// credit words read and added to over NoC #1, Tensix data both ways.
#[test]
fn the_exchange_runs_on_noc1() {
    in_two_chips(|a, wa, b, wb| {
        const ROUNDS: u32 = 40;
        for len in [4u32 << 10, 64 << 10] {
            let w = exchange_chain(a, wa, b, wb, len, ROUNDS, 2, Start::Preset, Niu::Noc1)
                .unwrap_or_else(|(e, w)| panic!("{len} B: {e}, words {w:?}"));
            assert_eq!(w, [2 * ROUNDS + 1; 2], "{len} B");
        }
    });
}

/// GDDR to GDDR on NoC #1, vectored over four channels: each piece through
/// its channel's NoC #1 port (the only one NoC #1 owns), and `Signal::Ethernet`
/// refused there (an Ethernet tile's NoC #1 coordinate is not established).
#[test]
fn gddr_pieces_move_on_noc1() {
    in_two_chips(|a, wa, b, wb| {
        let sink = tensix(2, 3);
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        let mut pieces = Vec::new();
        let mut want = Vec::new();
        for (i, (sc, dc)) in [(0u8, 4u8), (3, 7), (5, 1), (6, 2)].into_iter().enumerate() {
            let src = ga.channel(sc).unwrap().range(0x40_0000, 4096).unwrap();
            let dst = gb.channel(dc).unwrap().range(0x50_0000, 4096).unwrap();
            let data = pattern(4096, 0x90 + i as u8);
            a.dram_write(wa, src, &data).unwrap();
            b.dram_write(wb, dst, &vec![0xEE; 4096]).unwrap();
            pieces.push(Piece {
                src: Source::Dram(src),
                dst: Dest::Dram(dst),
                len: 4096,
            });
            want.push((dst, data));
        }
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let mut m =
            Mover::start_on(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, Niu::Noc1).unwrap();
        assert!(matches!(
            m.load_queue(
                a,
                wa,
                Dir::AToB,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Staged,
                    dst: Dest::Landed,
                    len: 256,
                    signal: Signal::Ethernet(link(1).b),
                }],
                0
            ),
            Err(LinkError::Invalid(_))
        ));
        m.load_entries(
            a,
            wa,
            Dir::AToB,
            Doorbell::Ready,
            &[Entry::Pieces {
                pieces,
                signal: Signal::Tensix(sink, CREDIT),
            }],
            0,
        )
        .unwrap();
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        for (i, (dst, data)) in want.iter().enumerate() {
            let mut got = vec![0u8; 4096];
            b.dram_read(wb, *dst, &mut got).unwrap();
            assert!(&got == data, "piece {i}");
        }
        assert_eq!(a.read32(wa, link(0).a.coord(), mover::ERROR).unwrap(), 0);
        assert_eq!(b.read32(wb, link(0).b.coord(), mover::ERROR).unwrap(), 0);
    });
}

/// The quiesce handshake (`queue::QUIESCE`, `link::park_quiesced`): a running
/// E1 acknowledges before it is held in reset, and its heartbeat then
/// stands; an E1 already parked cannot, and is reported as such, not waited
/// on forever.
#[test]
fn a_running_e1_quiesces_before_it_is_parked() {
    use tt_kernels::link::park_quiesced;
    in_two_chips(|a, wa, b, wb| {
        let l = link(0);
        let _m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        assert!(
            park_quiesced(a, wa, l.a).unwrap(),
            "a running E1 acknowledges"
        );
        let h = Mover::state(a, wa, l.a).unwrap().heartbeat;
        a.tick(100_000);
        assert_eq!(
            Mover::state(a, wa, l.a).unwrap().heartbeat,
            h,
            "then it is held"
        );
        assert!(
            !park_quiesced(a, wa, l.a).unwrap(),
            "a parked E1 cannot acknowledge"
        );
        // And a fresh start after a quiesced park runs (the word is cleared).
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        m.stage(a, wa, Dir::AToB, &pattern(256, 3)).unwrap();
        m.send(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 256)
            .unwrap();
    });
}

/// What one streamed run did ([`stream_through`]).
#[derive(Debug)]
struct Streamed {
    /// The host's refill refused a count past the bound (E1 sent an unwritten slot).
    refused: Option<String>,
    /// The host's loop gave up: the stream stopped short of written.
    stalled: bool,
    /// Signals the receiver made, and the entries whose bytes did not arrive whole.
    signals: u32,
    wrong: Vec<usize>,
    stats: tt_kernels::link::StreamStats,
}

/// How a streamed run's doorbell is rung.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Bell {
    /// Every transfer at once: E1 runs as far as the bound lets it.
    All,
    /// One more every fourth poll: E1 lags the host, which refills as far as it may.
    Stepped,
}

/// `n` entries the shape of a prefill chunk's exchanges (one 64-byte transfer, two of one
/// 32-byte piece and two of two pieces in every five: 1.2 pieces an entry, ~51 bytes of
/// descriptors an entry), each its own bytes from chip 0's L1 to chip 1's and a signal, streamed
/// from `start` (`ISSUED` and `READY` set there first) through `ring` (the list's own if `None`),
/// the host polling every `delay` more cycles.
#[allow(clippy::too_many_arguments)]
fn stream_through(
    a: &mut Dev<'_>,
    wa: &Window,
    b: &mut Dev<'_>,
    wb: &Window,
    n: usize,
    ring: Option<tt_kernels::link::RingShape>,
    start: u32,
    fault: Option<tt_kernels::link::StreamFault>,
    delay: u32,
    bell: Bell,
) -> Streamed {
    use tt_device::core_control::CYCLES_PER_POLL;
    use tt_kernels::link::{Entry, Piece, RingShape};
    let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
    const AT: u32 = 0x8_0000;
    // Entry `k`'s bytes: `(offset, lengths of its pieces, or one transfer's)`.
    let mut spans = Vec::new();
    let mut off = 0u32;
    for k in 0..n {
        let lens: &[u32] = match k % 5 {
            0 => &[64],
            1 | 2 => &[32],
            _ => &[32, 32],
        };
        spans.push((off, lens));
        off += lens.iter().sum::<u32>();
    }
    let total = off as usize;
    let data = pattern(total, 0x5A);
    a.write_fenced(wa, src, u64::from(AT), &data).unwrap();
    b.write_fenced(wb, dst, u64::from(AT), &vec![0xEE; total])
        .unwrap();
    b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
        .unwrap();
    let signal = Signal::Tensix(sink, CREDIT);
    let entries: Vec<Entry> = spans
        .iter()
        .enumerate()
        .map(|(k, &(off, lens))| match k % 5 {
            0 => Entry::One(Transfer {
                src: Source::Tensix(src, AT + off),
                dst: Dest::Tensix(dst, AT + off),
                len: lens[0],
                signal,
            }),
            _ => Entry::Pieces {
                // Gathered in reverse: a piece's slot in the stage is not its order in L1.
                pieces: lens
                    .iter()
                    .enumerate()
                    .rev()
                    .map(|(i, &len)| Piece {
                        src: Source::Tensix(src, AT + off + 32 * i as u32),
                        dst: Dest::Tensix(dst, AT + off + 32 * i as u32),
                        len,
                    })
                    .collect(),
                signal,
            },
        })
        .collect();
    let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
    let end = link(0).a.coord();
    if start != 0 {
        a.write32(wa, end, mover::queue::ISSUED, start).unwrap();
        a.write32(wa, end, mover::queue::READY, start).unwrap();
    }
    let list = m.encode(&entries).unwrap();
    let ring = ring.unwrap_or_else(|| RingShape::for_list(&list).unwrap());
    let mut st = m
        .stream_start(a, wa, Dir::AToB, Doorbell::Ready, list, ring)
        .unwrap();
    assert_eq!(st.base(), start);
    st.set_fault(fault);
    let last = start.wrapping_add(n as u32);
    let mut rung = start;
    let mut refused = None;
    let mut stalled = false;
    let mut quiet = 0u32;
    for poll in 0u32.. {
        rung = match bell {
            Bell::All => last,
            Bell::Stepped if poll % 4 == 0 && rung != last => rung.wrapping_add(1),
            Bell::Stepped => rung,
        };
        m.ring(a, wa, Dir::AToB, rung).unwrap();
        let before = st.sent();
        if let Err(e) = m.stream_refill(a, wa, &mut st) {
            refused = Some(e.to_string());
            break;
        }
        quiet = if st.sent() == before { quiet + 1 } else { 0 };
        if st.written_all() && rung == last {
            break;
        }
        if quiet > 2_000 {
            stalled = true;
            break;
        }
        a.tick(CYCLES_PER_POLL + delay);
    }
    if refused.is_none() && !stalled {
        if let Err(e) = m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), n as u32) {
            refused = Some(format!("the receiver's signals: {e}"));
        }
    }
    a.tick(300_000);
    let got = read(b, wb, dst, u64::from(AT), total);
    let wrong = spans
        .iter()
        .enumerate()
        .filter(|(_, &(off, lens))| {
            let r = off as usize..(off + lens.iter().sum::<u32>()) as usize;
            got[r.clone()] != data[r]
        })
        .map(|(k, _)| k)
        .collect();
    Streamed {
        refused,
        stalled,
        signals: b.read32(wb, sink, u64::from(CREDIT)).unwrap(),
        wrong,
        stats: st.stats(),
    }
}

/// A sender list several times its descriptors' region, streamed through a ring
/// (`tt_kernels::link::QueueStream`): 4,000 entries of a prefill chunk's shape (1.2 pieces an
/// entry, ~205 KB of descriptors against 64 KiB) arrive byte for byte, each signalled once,
/// whether the host refills at once or slowly enough that E1 waits at its bound, and across the
/// count's u32 wrap (the bound held one back at 0).
#[test]
fn a_list_several_times_the_region_streams_through_its_ring() {
    use tt_kernels::link::RingShape;
    const N: usize = 4_000;
    let descriptors = N as u64 * queue::ENTRY_BYTES + (N as u64 * 6 / 5) * queue::PIECE_BYTES;
    assert!(descriptors >= 3 * (queue::DESCRIPTORS_END - queue::LIST));
    in_two_chips(|a, wa, b, wb| {
        let r = stream_through(a, wa, b, wb, N, None, 0, None, 0, Bell::All);
        let ring = r.stats.ring.unwrap();
        eprintln!("prompt refill: {ring:?}, {:?}", r.stats);
        assert!(r.refused.is_none() && !r.stalled, "{r:?}");
        assert!(
            r.wrong.is_empty(),
            "entries short: {:?}",
            &r.wrong[..r.wrong.len().min(8)]
        );
        assert_eq!(r.signals, N as u32, "one signal an entry");
        assert!(ring.slots < N as u32 / 3, "{ring:?}: several laps");
    });
    // A slow refill through a small ring (its piece area wrapping every few entries), from
    // just short of the count's wrap: E1 waits at its bound, and nothing is lost or sent twice.
    in_two_chips(|a, wa, b, wb| {
        let ring = RingShape {
            slots: 8,
            pieces: 9,
        };
        let r = stream_through(
            a,
            wa,
            b,
            wb,
            120,
            Some(ring),
            u32::MAX - 30,
            None,
            400_000,
            Bell::All,
        );
        eprintln!("slow refill: {:?}", r.stats);
        assert!(r.refused.is_none() && !r.stalled, "{r:?}");
        assert!(r.wrong.is_empty(), "entries short: {:?}", r.wrong);
        assert_eq!(r.signals, 120);
        assert_eq!(r.stats.min_ahead, 0, "E1 reached its bound");
        assert!(
            r.stats.stalled > std::time::Duration::ZERO,
            "and waited there"
        );
    });
}

/// The stream's hazard rule, each part mutated (`StreamFault`), is caught: LIMIT one past what
/// is written (E1 sends a slot the host has not written: the host's refill refuses its count),
/// a slot rewritten one send early (an entry overwritten before E1 sent it: its bytes never
/// arrive), LIMIT never advanced (E1 stops at the first window). Each against the same run
/// unmutated, which is whole.
#[test]
fn each_mutation_of_the_streams_hazard_rule_is_caught() {
    use tt_kernels::link::{RingShape, StreamFault};
    const N: usize = 60;
    // A piece area that fills before the slots (pieces wrap), and one that never does (the
    // slots alone hold E1 back, as the slot mutation needs).
    let tight = RingShape {
        slots: 8,
        pieces: 9,
    };
    let slotted = RingShape {
        slots: 8,
        pieces: 100,
    };
    for (fault, ring, delay, bell) in [
        (None, tight, 400_000, Bell::All),
        (None, slotted, 0, Bell::Stepped),
        (Some(StreamFault::LimitEarly), tight, 400_000, Bell::All),
        (Some(StreamFault::SlotEarly), slotted, 0, Bell::Stepped),
        (Some(StreamFault::NoAdvance), tight, 0, Bell::All),
    ] {
        in_two_chips(|a, wa, b, wb| {
            let r = stream_through(a, wa, b, wb, N, Some(ring), 0, fault, delay, bell);
            eprintln!("{fault:?} ({bell:?}): {r:?}");
            match fault {
                None => {
                    assert!(
                        r.refused.is_none() && !r.stalled && r.wrong.is_empty(),
                        "{r:?}"
                    );
                    assert_eq!(r.signals, N as u32);
                }
                Some(StreamFault::LimitEarly) => {
                    let why = r.refused.as_deref().unwrap_or("");
                    assert!(why.contains("past its stream's bound"), "not caught: {r:?}");
                }
                Some(StreamFault::SlotEarly) => {
                    assert!(!r.wrong.is_empty(), "not caught: {r:?}");
                }
                Some(StreamFault::NoAdvance) => {
                    assert!(r.stalled, "{r:?}");
                    assert!((r.signals as usize) < N && !r.wrong.is_empty(), "{r:?}");
                }
            }
        });
    }
}

/// LIMIT is never written 0 (the firmware's "no bound"): a stream whose last transfer would be
/// count 0 modulo 2^32 is refused before anything is written (LIMIT and LEN as they were), and
/// one ending a transfer short of it, or crossing it, streams whole. Negative control: the
/// refused list one entry shorter is accepted from the same count.
#[test]
fn a_stream_ending_at_count_zero_is_refused() {
    use tt_kernels::link::{Entry, RingShape};
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let entry = |k: u32| {
            Entry::One(Transfer {
                src: Source::Tensix(src, 0x8_0000 + 64 * k),
                dst: Dest::Tensix(dst, 0x8_0000 + 64 * k),
                len: 64,
                signal: Signal::Tensix(sink, CREDIT),
            })
        };
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        let end = link(0).a.coord();
        let start = u32::MAX - 3;
        a.write32(wa, end, queue::ISSUED, start).unwrap();
        a.write32(wa, end, queue::READY, start).unwrap();
        let before = (
            a.read32(wa, end, queue::LIMIT).unwrap(),
            a.read32(wa, end, queue::LEN).unwrap(),
        );
        let ring = RingShape::with_slots(2).unwrap();
        let four: Vec<Entry> = (0..4).map(entry).collect();
        let list = m.encode(&four).unwrap();
        match m.stream_start(a, wa, Dir::AToB, Doorbell::Ready, list, ring) {
            Err(LinkError::Invalid(why)) => assert!(why.contains("count 0"), "{why}"),
            other => panic!("a stream ending at count 0: {:?}", other.map(|s| s.len())),
        }
        let after = (
            a.read32(wa, end, queue::LIMIT).unwrap(),
            a.read32(wa, end, queue::LEN).unwrap(),
        );
        assert_eq!(after, before, "nothing written");
        // The control: three entries from the same count end at u32::MAX, and stream.
        let three: Vec<Entry> = (0..3).map(entry).collect();
        let list = m.encode(&three).unwrap();
        let st = m
            .stream_start(a, wa, Dir::AToB, Doorbell::Ready, list, ring)
            .unwrap();
        assert_eq!(st.base(), start);
        assert_ne!(a.read32(wa, end, queue::LIMIT).unwrap(), 0);
    });
    // Crossing count 0 (not ending at it) streams whole, the bound held back at the wrap.
    in_two_chips(|a, wa, b, wb| {
        let ring = tt_kernels::link::RingShape {
            slots: 4,
            pieces: 6,
        };
        let r = stream_through(
            a,
            wa,
            b,
            wb,
            9,
            Some(ring),
            u32::MAX - 3,
            None,
            0,
            Bell::All,
        );
        assert!(r.refused.is_none() && !r.stalled, "{r:?}");
        assert!(r.wrong.is_empty(), "entries short: {:?}", r.wrong);
        assert_eq!(r.signals, 9);
    });
}

/// `n` transfers of a window's gate: transfer `i` of 1 to 90 pieces (past the 64 requests an ID
/// has outstanding at once), its pieces' ranges on both cards and their bytes, every size a
/// different one, none past `max`.
#[allow(clippy::type_complexity)]
fn window_list(
    (a, wa): (&mut Dev<'_>, &Window),
    (b, wb): (&mut Dev<'_>, &Window),
    n: usize,
    max: u32,
    sink: NocCoord<Noc0>,
) -> (Vec<Entry>, Vec<Vec<(tt_isa::dram::DramRange, Vec<u8>)>>) {
    let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
    let (mut entries, mut wants) = (Vec::new(), Vec::new());
    for i in 0..n {
        let count = [1usize, 7, 90, 2, 33][i % 5];
        // The whole of a transfer where it has one piece: its data and its piece fill a slot.
        let len = match count {
            1 => (max - 16) / 64 * 64,
            _ => 64 * (1 + (i % 4) as u32),
        };
        let (mut pieces, mut want) = (Vec::new(), Vec::new());
        for p in 0..count {
            let at = 0x10_0000 + (i * 0x2_0000 + p * 0x400) as u64;
            let from = ga.channel(((i + p) % 8) as u8).unwrap();
            let to = gb.channel(((i + 3 * p + 1) % 8) as u8).unwrap();
            let src = from.range(at, u64::from(len)).unwrap();
            let dst = to.range(at + 0x400_0000, u64::from(len)).unwrap();
            let data = pattern(len as usize, (i * 31 + p * 7) as u8);
            a.dram_write(wa, src, &data).unwrap();
            b.dram_write(wb, dst, &vec![0xEE; len as usize]).unwrap();
            pieces.push(Piece {
                src: Source::Dram(src),
                dst: Dest::Dram(dst),
                len,
            });
            want.push((dst, data));
        }
        assert!(vectored_bytes(&pieces) <= u64::from(max));
        entries.push(Entry::Pieces {
            pieces,
            signal: Signal::Tensix(sink, CREDIT),
        });
        wants.push(want);
    }
    (entries, wants)
}

/// Whether every piece of a transfer is there (`true`), or none of it is (`false`).
#[track_caller]
fn landed(
    b: &mut Dev<'_>,
    wb: &Window,
    i: usize,
    want: &[(tt_isa::dram::DramRange, Vec<u8>)],
    there: bool,
) {
    for (p, (dst, data)) in want.iter().enumerate() {
        let mut got = vec![0u8; data.len()];
        b.dram_read(wb, *dst, &mut got).unwrap();
        match there {
            true => assert!(&got == data, "transfer {i}, piece {p}"),
            false => assert!(got.iter().all(|&v| v == 0xEE), "transfer {i} moved early"),
        }
    }
}

/// Window mode (`queue::WINDOW`), at every depth: a list several times the window arrives byte
/// for byte; whenever the receiver has signalled `k` transfers the first `k` are whole, however
/// many follow behind; and nothing past the doorbell or the limit moves. A second list, rung
/// through a Tensix word, starts at its first entry.
#[test]
fn a_window_moves_what_may_go_in_order_and_signals_each_after_its_data() {
    for window in [2u32, 4, 8] {
        in_two_chips(|a, wa, b, wb| {
            const N: usize = 23;
            let (sink, bell) = (tensix(2, 3), tensix(5, 4));
            b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
                .unwrap();
            a.write_fenced(wa, bell, u64::from(CREDIT), &[0; 16])
                .unwrap();
            let image = tt_firmware_images::ETH_E1;
            let mut m =
                Mover::start_one_way(a, wa, b, wb, link(0), image, Niu::Noc1, Dir::AToB, window)
                    .unwrap();
            let max = queue::window_slot_bytes(window);
            assert_eq!(m.max_transfer(), max);
            let (list, want) = window_list((a, wa), (b, wb), N, max, sink);
            m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &list, 12)
                .unwrap();
            // Rung for five: five go.
            m.ring(a, wa, Dir::AToB, 5).unwrap();
            m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 5)
                .unwrap();
            a.tick(300_000);
            assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 5);
            for (i, w) in want.iter().enumerate() {
                landed(b, wb, i, w, i < 5);
            }
            // Rung for all: twelve go, the limit.
            m.ring(a, wa, Dir::AToB, N as u32).unwrap();
            m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 12)
                .unwrap();
            a.tick(300_000);
            assert_eq!(b.read32(wb, sink, u64::from(CREDIT)).unwrap(), 12);
            landed(b, wb, 12, &want[12], false);
            // The rest, looked at while they go: what is signalled is whole.
            m.set_queue_limit(a, wa, Dir::AToB, N as u32).unwrap();
            let mut seen = 12;
            while seen < N {
                let k = b.read32(wb, sink, u64::from(CREDIT)).unwrap() as usize;
                assert!(k >= seen && k <= N, "{k} signalled after {seen}");
                for (i, w) in want.iter().enumerate().take(k).skip(seen) {
                    landed(b, wb, i, w, true);
                }
                seen = k;
                a.tick(500);
                assert_eq!(a.read32(wa, link(0).a.coord(), mover::ERROR).unwrap(), 0);
                assert_eq!(b.read32(wb, link(0).b.coord(), mover::ERROR).unwrap(), 0);
            }
            for (i, w) in want.iter().enumerate() {
                landed(b, wb, i, w, true);
            }
            // Another list, its doorbell a Tensix word that counts on from the first's.
            m.wait_word(a, wa, link(0).a, link(0).a.coord(), queue::ISSUED, N as u32)
                .unwrap();
            a.write_fenced(wa, bell, u64::from(CREDIT), &(N as u32).to_le_bytes())
                .unwrap();
            let (list, want) = window_list((a, wa), (b, wb), 6, max, sink);
            m.load_entries(a, wa, Dir::AToB, Doorbell::Tensix(bell, CREDIT), &list, 0)
                .unwrap();
            a.tick(300_000);
            landed(b, wb, 0, &want[0], false);
            a.write_fenced(wa, bell, u64::from(CREDIT), &(N as u32 + 6).to_le_bytes())
                .unwrap();
            m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), N as u32 + 6)
                .unwrap();
            for (i, w) in want.iter().enumerate() {
                landed(b, wb, i, w, true);
            }
            // Held in reset with nothing in flight.
            assert!(park_quiesced(a, wa, link(0).a).unwrap(), "window {window}");
            assert!(park_quiesced(b, wb, link(0).b).unwrap(), "window {window}");
        });
    }
}

/// A landing slot is not sent to again before it is written out: the first transfer's 700 small
/// pieces take far longer to write than the transfers behind it take to arrive, so one sent into its
/// slot early would be what its last pieces carry.
#[test]
fn a_transfer_slow_to_write_out_keeps_its_slot() {
    in_two_chips(|a, wa, b, wb| {
        const WINDOW: u32 = 4;
        let sink = tensix(2, 3);
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        let image = tt_firmware_images::ETH_E1;
        let mut m =
            Mover::start_one_way(a, wa, b, wb, link(0), image, Niu::Noc1, Dir::AToB, WINDOW)
                .unwrap();
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        let whole = (m.max_transfer() - 16) / 64 * 64;
        let (mut list, mut want) = (Vec::new(), Vec::new());
        for i in 0..12u32 {
            let (count, len) = if i % 6 == 0 { (700, 64) } else { (1, whole) };
            let (mut pieces, mut all) = (Vec::new(), Vec::new());
            for p in 0..count {
                let at = 0x10_0000 + u64::from(i) * 0x2_0000 + u64::from(p) * 128;
                let src = ga.channel((i % 8) as u8).unwrap();
                let dst = gb.channel(((i + 1) % 8) as u8).unwrap();
                let src = src.range(at, len.into()).unwrap();
                let dst = dst.range(at + 0x400_0000, len.into()).unwrap();
                let data = pattern(len as usize, (i * 31 + p * 7) as u8);
                a.dram_write(wa, src, &data).unwrap();
                pieces.push(Piece {
                    src: Source::Dram(src),
                    dst: Dest::Dram(dst),
                    len,
                });
                all.push((dst, data));
            }
            let signal = Signal::Tensix(sink, CREDIT);
            list.push(Entry::Pieces { pieces, signal });
            want.push(all);
        }
        m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &list, 0)
            .unwrap();
        m.ring(a, wa, Dir::AToB, 12).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 12)
            .unwrap();
        for (i, w) in want.iter().enumerate() {
            landed(b, wb, i, w, true);
        }
    });
}

/// What a window refuses: a depth that is none, a list the other way, a transfer past a slot or of
/// no pieces, and a host-posted send once its slots are in use; and a receiver stops at a record
/// from past the one it waits for.
#[test]
fn a_windows_refusals_and_a_record_out_of_order() {
    in_two_chips(|a, wa, b, wb| {
        let image = tt_firmware_images::ETH_E1;
        let sink = tensix(2, 3);
        b.write_fenced(wb, sink, u64::from(CREDIT), &[0; 16])
            .unwrap();
        for bad in [1u32, 3, 16] {
            let r = Mover::start_one_way(a, wa, b, wb, link(0), image, Niu::Noc1, Dir::AToB, bad);
            assert!(matches!(r, Err(LinkError::Invalid(_))), "window {bad}");
        }
        let mut m =
            Mover::start_one_way(a, wa, b, wb, link(0), image, Niu::Noc1, Dir::AToB, 4).unwrap();
        // Posted sends go either way before the queue is loaded.
        m.send(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 32)
            .unwrap();
        m.send(b, wb, Dir::BToA, Source::Staged, Dest::Landed, 32)
            .unwrap();
        let (list, want) = window_list((a, wa), (b, wb), 1, queue::window_slot_bytes(4), sink);
        let long = window_list((a, wa), (b, wb), 1, mover::MAX_LEN, sink).0;
        let one = Entry::One(Transfer {
            src: Source::Staged,
            dst: Dest::Landed,
            len: 32,
            signal: Signal::None,
        });
        let bell = Doorbell::Ready;
        let mut refused = |d: &mut Dev<'_>, w: &Window, dir: Dir, l: &[Entry]| {
            let r = m.load_entries(d, w, dir, bell, l, 0);
            assert!(matches!(r, Err(LinkError::Invalid(_))), "{r:?}");
        };
        refused(b, wb, Dir::BToA, &list);
        refused(a, wa, Dir::AToB, &long);
        refused(a, wa, Dir::AToB, &[one]);
        window_list((a, wa), (b, wb), 1, queue::window_slot_bytes(4), sink);
        m.load_entries(a, wa, Dir::AToB, bell, &list, 0).unwrap();
        let r = [
            m.post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 32),
            m.post(b, wb, Dir::BToA, Source::Staged, Dest::Landed, 32),
        ];
        assert!(
            r.iter().all(|r| matches!(r, Err(LinkError::Invalid(_)))),
            "{r:?}"
        );
        let start = m.start_seq(Dir::AToB);
        m.ring(a, wa, Dir::AToB, 1).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(CREDIT), 1)
            .unwrap();
        landed(b, wb, 0, &want[0], true);
        // Transfer 6's record where transfer 2's belongs: the same slot, a lap ahead.
        let mut forged = [0u8; 32];
        for at in [0, 28] {
            forged[at..at + 4].copy_from_slice(&(start + 6).to_le_bytes());
        }
        let slot = u64::from((start + 1) % 4);
        let at = mover::ring::RX_RECORDS + slot * mover::ring::RECORD_BYTES;
        b.eth_write_fenced(wb, link(0).b, at, &forged).unwrap();
        a.tick(300_000);
        assert_eq!(
            b.read32(wb, link(0).b.coord(), mover::ERROR).unwrap(),
            mover::error::RECORD_SEQ
        );
    });
}
