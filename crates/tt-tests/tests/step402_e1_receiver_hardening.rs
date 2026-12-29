//! The E1 mover's receiver hardening in queue mode (`tt_isa::eth::mover::INBOX`, `ACK`) and in a
//! window (`mover::queue::WINDOW`, a mesh's exchanges), dual-chip simulator.
//!
//! Every session of a mover starts each direction at a random nonzero number
//! (`tt_kernels::link::Mover::start_seq`), so a record or acknowledgement an earlier session left
//! on the wire is out of sequence for this one. A receiver takes only the next record, a sender
//! only the acknowledgement of its send outstanding; the last one again is idle; anything else is
//! an anomaly: counted, the card's waits cancelled at the tile the host named
//! (`mover::ABORT_TILE`, a mesh's unit 0, `mover::ANOMALY_ABORT`), E1 stopped with its code.
//!
//! Stale packets are TT-link-written on queue 2 from the partner's tile while its E1 is idle, as
//! an old session's would arrive (ttsim delivers them, divergence row 56). The claims:
//! * an earlier session's record is stopped, counted and aborted, nothing forwarded; **negative
//!   control:** the image as it took records before (`mover::PROBE_LEGACY_ACCEPT`) forwards it;
//! * a duplicate of the last record is idle, and the link runs on;
//! * a record that skips one is an anomaly;
//! * an acknowledgement of 0 is ignored (`ACKED` unchanged, the link runs on), a stale one and
//!   one ahead of the send are anomalies;
//! * a second host-posted send before the first's acknowledgement is refused;
//! * numbering crosses the wrap (0 skipped) posted, queued, and in a mesh's traced replay run
//!   twice, metered, and streamed;
//! * in a mesh, an anomaly ends the exchange with its code at once, and the mesh refuses more;
//! * the two known limits stay named and never yield data: an abort a later paired packet
//!   cleared (the next exchange waits out its deadline and is named from the stopped E1), and an
//!   `ACK_SEQ` whose partner card is not told (its exchange too).
//!
//! In a window, whose records and counts have places of their own (`ring::RX_RECORDS`,
//! `ring::TX_ACKED`):
//! * an earlier session's record in the next transfer's place is stopped; **negative control:** a
//!   session whose count starts where the earlier one's stood, as every window's did at 0, takes it;
//! * a count acknowledged that falls, passes what was sent, or has more written out than landed is
//!   an anomaly; **negative control:** the unchecked image goes on.
//!
//! The bring-up proof's own anomaly (named, no abort, before any tile is configured) is
//! `step396_link_bringup::a_record_out_of_sequence_fails_the_proof_by_name`.

#![cfg(not(feature = "silicon"))]

use tt_device::{tlb::WindowKind, Device, Window};
use tt_isa::eth::mover::{queue, ring};
use tt_isa::eth::{mover, EthTile, Ethernet};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::link::{
    probe_seq_start, Dest, Dir, Doorbell, Entry, Link, LinkError, Mover, Piece, Signal, Source,
    Transfer,
};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{probe_stream, Mesh, MeshError};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::DramTensor;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

type Dev<'a> = Device<LibTtsim<'a>>;

/// `bh_x2`'s two links, `(chip 0 x, chip 1 x)` (`step13_ethernet`).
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

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(29).wrapping_add(seed))
        .collect()
}

/// `f` on both chips, every mover's directions starting at `starts` (`[a -> b, b -> a]`), or at
/// random with `None`.
#[track_caller]
fn in_two_chips(
    starts: Option<[u32; 2]>,
    f: impl FnOnce(&mut Dev<'_>, &Window, &mut Dev<'_>, &Window),
) {
    if let Err(e) = fork_scope(|| {
        probe_seq_start(starts);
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

/// Where a forged packet is staged on the tile that sends it (its E1 idle).
const FORGE: u64 = mover::TX_STAGE + 0x1000;

/// TT-link-write `words` from `from` (on `d`'s chip, its E1 idle) to `to` in its cable
/// partner's L1, on queue 2, as a stale packet of an earlier session would arrive; then let both
/// chips run.
fn inject(d: &mut Dev<'_>, w: &Window, from: EthTile, to: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    d.eth_write_fenced(w, from, FORGE, &bytes).unwrap();
    d.eth_tt_link_write(w, from, FORGE, to, bytes.len())
        .unwrap()
        .unwrap();
    d.tick(300_000);
}

/// A whole record (`mover::INBOX`): `seq` in words 0 and 7, `len` bytes of the landing buffer to
/// `dst` (`(x, y, addr)` on the receiving chip), no signal.
fn record(seq: u32, len: u32, dst: (u8, u8, u32)) -> [u32; 8] {
    let (x, y, addr) = dst;
    [seq, len, u32::from(x), u32::from(y), addr, 0, 0, seq]
}

/// An acknowledgement (`mover::ACK`).
fn ack(seq: u32) -> [u32; 4] {
    [seq, 0, 0, 0]
}

/// Where a forwarded record would write, and the tile whose abort word an anomaly writes.
const DST: (u8, u8, u32) = (6, 7, 0x9_0000);
const ABORT_AT: (u8, u8) = (2, 3);

fn read(d: &mut Dev<'_>, w: &Window, c: NocCoord<Noc0>, addr: u64, len: usize) -> Vec<u8> {
    let mut got = vec![0u8; len];
    d.read(w, c, addr, &mut got).unwrap();
    got
}

/// An earlier session's first record (number 1) reaching link 0's receiver, which this session
/// started at 0x5EED_0001: stopped (`RECORD_SEQ`), counted with what it expected and what came,
/// its abort written into the named tile's `dataflow::ABORT`, nothing forwarded. Negative
/// control: with `PROBE_LEGACY_ACCEPT` on both ends -- the image as it took records before --
/// the same record is forwarded over the destination's sentinel, no abort.
#[test]
fn an_old_sessions_record_is_stopped_and_the_unchecked_image_forwards_it() {
    const START: u32 = 0x5EED_0001;
    for legacy in [false, true] {
        in_two_chips(Some([START, 0x7700_0000]), |a, wa, b, wb| {
            let l = link(0);
            let dst = tensix(DST.0, DST.1);
            let abort_at = tensix(ABORT_AT.0, ABORT_AT.1);
            let landed = pattern(64, 0x31);
            b.write_fenced(wb, dst, u64::from(DST.2), &[0xEE; 64])
                .unwrap();
            b.write32(wb, abort_at, tt_isa::dataflow::ABORT, 0).unwrap();
            let _m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
            b.eth_write_fenced(wb, l.b, mover::RX_LAND, &landed)
                .unwrap();
            Mover::set_abort_tile(b, wb, l.b, Some(abort_at)).unwrap();
            if legacy {
                a.write32(wa, l.a.coord(), mover::PROBE_LEGACY_ACCEPT, 1)
                    .unwrap();
                b.write32(wb, l.b.coord(), mover::PROBE_LEGACY_ACCEPT, 1)
                    .unwrap();
            }
            inject(a, wa, l.a, mover::INBOX, &record(1, 64, DST));
            let st = Mover::state(b, wb, l.b).unwrap();
            let got = read(b, wb, dst, u64::from(DST.2), 64);
            let abort = b.read32(wb, abort_at, tt_isa::dataflow::ABORT).unwrap();
            eprintln!("legacy {legacy}: receiver {st:?}, abort word {abort:#x}");
            if legacy {
                assert_eq!(
                    (st.error, st.received, st.anomalies),
                    (0, 1, 0),
                    "the unchecked image takes the old record: {st:?}"
                );
                assert_eq!(got, landed, "and forwards the landing buffer");
                assert_eq!(abort, 0);
            } else {
                assert_eq!(
                    (st.error, st.received, st.anomalies, st.anomaly),
                    (
                        mover::error::RECORD_SEQ,
                        START,
                        1,
                        [mover::next_seq(START), 1]
                    ),
                    "{st:?}"
                );
                assert!(got.iter().all(|&v| v == 0xEE), "nothing forwarded");
                assert_eq!(
                    abort,
                    mover::ANOMALY_ABORT,
                    "the named tile's waits cancelled"
                );
            }
        });
    }
}

/// The last record again (the sender's staged record re-sent, as a TX queue's resend would
/// carry it): idle -- not forwarded again, not counted -- and the link runs on.
#[test]
fn a_duplicate_record_is_idle_and_the_link_runs_on() {
    in_two_chips(None, |a, wa, b, wb| {
        let l = link(0);
        let dst = tensix(DST.0, DST.1);
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        let data = pattern(256, 7);
        m.stage(a, wa, Dir::AToB, &data).unwrap();
        let s = m
            .post(
                a,
                wa,
                Dir::AToB,
                Source::Staged,
                Dest::Tensix(dst, DST.2),
                256,
            )
            .unwrap();
        m.wait(a, wa, Dir::AToB, s).unwrap();
        assert_eq!(read(b, wb, dst, u64::from(DST.2), 256), data);
        b.write_fenced(wb, dst, u64::from(DST.2), &[0xEE; 256])
            .unwrap();
        let before = Mover::state(b, wb, l.b).unwrap();
        a.eth_tt_link_write(wa, l.a, mover::RECORD_STAGE, mover::INBOX, 32)
            .unwrap()
            .unwrap();
        a.tick(300_000);
        let st = Mover::state(b, wb, l.b).unwrap();
        assert_eq!(st.inbox, [s, s], "the duplicate landed");
        assert_eq!(
            (st.error, st.received, st.anomalies),
            (0, s, 0),
            "idle: {st:?}"
        );
        assert_ne!(st.heartbeat, before.heartbeat, "still running");
        assert!(
            read(b, wb, dst, u64::from(DST.2), 256)
                .iter()
                .all(|&v| v == 0xEE),
            "not forwarded again"
        );
        let next = pattern(256, 9);
        m.stage(a, wa, Dir::AToB, &next).unwrap();
        let t = m
            .post(
                a,
                wa,
                Dir::AToB,
                Source::Staged,
                Dest::Tensix(dst, DST.2),
                256,
            )
            .unwrap();
        assert_eq!(t, mover::next_seq(s));
        m.wait(a, wa, Dir::AToB, t).unwrap();
        assert_eq!(read(b, wb, dst, u64::from(DST.2), 256), next);
    });
}

/// A record one past the next: an anomaly, with no tile named nothing aborted.
#[test]
fn a_record_that_skips_one_is_an_anomaly() {
    const START: u32 = 0x0000_0FFE;
    in_two_chips(Some([START, 9]), |a, wa, b, wb| {
        let l = link(0);
        let _m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        let skip = mover::seq_advance(START, 2);
        inject(
            a,
            wa,
            l.a,
            mover::INBOX,
            &record(skip, 16, (mover::NO_TILE as u8, 0, 0)),
        );
        let st = Mover::state(b, wb, l.b).unwrap();
        assert_eq!(
            (st.error, st.received, st.anomalies, st.anomaly),
            (
                mover::error::RECORD_SEQ,
                START,
                1,
                [mover::next_seq(START), skip]
            ),
            "{st:?}"
        );
    });
}

/// Acknowledgements on link 0's sender after two sends: 0 is empty (ignored, `ACKED` unchanged,
/// the next send acknowledged as ever); one older than the last is stale, an anomaly; in a fresh
/// pair, one past the send outstanding is an anomaly too.
#[test]
fn an_ack_of_zero_is_ignored_and_stale_or_future_ones_are_anomalies() {
    const START: u32 = 0x00AB_C000;
    in_two_chips(Some([START, 5]), |a, wa, b, wb| {
        let l = link(0);
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        m.stage(a, wa, Dir::AToB, &pattern(64, 1)).unwrap();
        for _ in 0..2 {
            m.send(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
                .unwrap();
        }
        let two = mover::seq_advance(START, 2);
        inject(b, wb, l.b, mover::ACK, &ack(0));
        let st = Mover::state(a, wa, l.a).unwrap();
        assert_eq!(
            (st.error, st.sent, st.acked, st.ack_word, st.anomalies),
            (0, two, two, 0, 0),
            "an acknowledgement of 0 ignored: {st:?}"
        );
        m.send(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
            .unwrap();
        let three = mover::next_seq(two);
        inject(b, wb, l.b, mover::ACK, &ack(mover::next_seq(START)));
        let st = Mover::state(a, wa, l.a).unwrap();
        assert_eq!(
            (st.error, st.acked, st.anomalies, st.anomaly),
            (
                mover::error::ACK_SEQ,
                three,
                1,
                [three, mover::next_seq(START)]
            ),
            "a stale acknowledgement: {st:?}"
        );
    });
    in_two_chips(Some([START, 5]), |a, wa, b, wb| {
        let l = link(0);
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        m.stage(a, wa, Dir::AToB, &pattern(64, 1)).unwrap();
        m.send(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
            .unwrap();
        let one = mover::next_seq(START);
        inject(b, wb, l.b, mover::ACK, &ack(mover::next_seq(one)));
        let st = Mover::state(a, wa, l.a).unwrap();
        assert_eq!(
            (st.error, st.acked, st.anomalies, st.anomaly),
            (mover::error::ACK_SEQ, one, 1, [one, mover::next_seq(one)]),
            "an acknowledgement of no send: {st:?}"
        );
    });
}

/// One host-posted send at a time: a second before the first's acknowledgement is refused, its
/// descriptor untouched; once acknowledged the next goes.
#[test]
fn a_second_post_before_its_acknowledgement_is_refused() {
    in_two_chips(None, |a, wa, b, wb| {
        let l = link(0);
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        m.stage(a, wa, Dir::AToB, &pattern(64, 2)).unwrap();
        b.park_e1(wb, l.b).unwrap();
        let s = m
            .post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
            .unwrap();
        a.tick(300_000);
        match m.post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 32) {
            Err(LinkError::Invalid(why)) => {
                assert!(
                    why.contains("waits for the last one's acknowledgement"),
                    "{why}"
                )
            }
            other => panic!("a second post went: {other:?}"),
        }
        assert_eq!(a.read32(wa, l.a.coord(), mover::SEND_SEQ).unwrap(), s);
        assert_eq!(a.read32(wa, l.a.coord(), mover::SEND_LEN).unwrap(), 64);
    });
    in_two_chips(None, |a, wa, b, wb| {
        let mut m = Mover::start(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1).unwrap();
        m.stage(a, wa, Dir::AToB, &pattern(64, 2)).unwrap();
        let s = m
            .post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
            .unwrap();
        m.wait(a, wa, Dir::AToB, s).unwrap();
        let t = m
            .post(a, wa, Dir::AToB, Source::Staged, Dest::Landed, 64)
            .unwrap();
        m.wait(a, wa, Dir::AToB, t).unwrap();
    });
}

/// Starts just short of the wrap: host-posted sends `b -> a` number 0xFFFF_FFFE, 0xFFFF_FFFF,
/// 1, 2, and a queue `a -> b` 0xFFFF_FFFF, 1, 2, 3 -- 0 skipped both ways, every byte and signal
/// where it belongs, no anomaly.
#[test]
fn numbers_cross_the_wrap_posted_and_queued() {
    const AB: u32 = 0xFFFF_FFFE;
    const BA: u32 = 0xFFFF_FFFD;
    in_two_chips(Some([AB, BA]), |a, wa, b, wb| {
        let l = link(0);
        let (ta, tb, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        const LEN: u32 = 256;
        let mut m = Mover::start(a, wa, b, wb, l, tt_firmware_images::ETH_E1).unwrap();
        assert_eq!((m.start_seq(Dir::AToB), m.start_seq(Dir::BToA)), (AB, BA));
        // Posted, b -> a.
        let mut seqs = Vec::new();
        for i in 0..4u32 {
            let data = pattern(LEN as usize, 0x40 + i as u8);
            m.stage(b, wb, Dir::BToA, &data).unwrap();
            let s = m
                .post(
                    b,
                    wb,
                    Dir::BToA,
                    Source::Staged,
                    Dest::Tensix(ta, 0x8_0000 + i * LEN),
                    LEN,
                )
                .unwrap();
            m.wait(b, wb, Dir::BToA, s).unwrap();
            assert_eq!(
                read(a, wa, ta, u64::from(0x8_0000 + i * LEN), LEN as usize),
                data
            );
            seqs.push(s);
        }
        assert_eq!(seqs, [0xFFFF_FFFE, 0xFFFF_FFFF, 1, 2]);
        // Queued, a -> b.
        let src: Vec<Vec<u8>> = (0..4).map(|i| pattern(LEN as usize, 0x60 + i)).collect();
        for (i, d) in src.iter().enumerate() {
            a.write_fenced(wa, ta, 0x9_0000 + (i as u64) * u64::from(LEN), d)
                .unwrap();
        }
        b.write_fenced(wb, sink, tt_isa::dm::CREDITS, &[0; 16])
            .unwrap();
        let list: Vec<Transfer> = (0..4)
            .map(|i| Transfer {
                src: Source::Tensix(ta, 0x9_0000 + i * LEN),
                dst: Dest::Tensix(tb, 0xA_0000 + i * LEN),
                len: LEN,
                signal: Signal::Tensix(sink, tt_isa::dm::CREDITS as u32),
            })
            .collect();
        m.load_queue(a, wa, Dir::AToB, Doorbell::Ready, &list, 0)
            .unwrap();
        m.ring(a, wa, Dir::AToB, 4).unwrap();
        m.wait_word(b, wb, l.b, sink, tt_isa::dm::CREDITS, 4)
            .unwrap();
        a.tick(300_000);
        for (i, d) in src.iter().enumerate() {
            let at = 0xA_0000 + (i as u64) * u64::from(LEN);
            assert_eq!(&read(b, wb, tb, at, LEN as usize), d, "transfer {i}");
        }
        let (tx, rx) = (
            Mover::state(a, wa, l.a).unwrap(),
            Mover::state(b, wb, l.b).unwrap(),
        );
        assert_eq!(
            (tx.error, tx.issued, tx.sent, tx.acked, tx.anomalies),
            (0, 4, 3, 3, 0),
            "{tx:?}"
        );
        assert_eq!(mover::seq_count(AB, tx.sent), 4);
        assert_eq!((rx.error, rx.received, rx.anomalies), (0, 3, 0), "{rx:?}");
        assert_eq!(tx.received, 2, "a received the posted four, to 2");
    });
}

type S<'a> = Session<LibTtsim<'a>>;

/// `f` on a mesh of two sessions of two tiles each, every mover's directions starting at
/// `starts` (random with `None`).
fn with_mesh(starts: Option<[u32; 2]>, f: impl FnOnce(&mut Mesh<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        probe_seq_start(starts);
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<S<'_>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(2),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions: [S<'_>; 2] = sessions.try_into().ok().unwrap();
        let links = [link(0), link(1)];
        let mut mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        f(&mut mesh);
    }) {
        panic!("{e}");
    }
}

fn fractions(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / 4096.0)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every end of the mesh: running, no anomaly; each sender's `SENT` and each receiver's
/// `RECEIVED` the same number, both counts acknowledged the last transfer's (before the first,
/// the session's start: a proof's send is none). Returns that number. A sequence anomaly stops its E1 (`error`); a receiver's
/// `anomalies` also counts signals whose old value was not the last plus one, which a mesh's
/// exchange op makes normal (it takes its `ARRIVED` credits back off the word), so only a
/// sender's, which signals nothing, must stay 0.
// `s` names a sender: it indexes every per-sender array alike.
#[allow(clippy::needless_range_loop)]
fn all_ends_clean(mesh: &mut Mesh<LibTtsim<'_>>) -> [u32; 2] {
    // A receiver signals before it acknowledges: let the last acknowledgements land.
    mesh.card(0).device().tick(300_000);
    let mut sent = [0; 2];
    for s in 0..2 {
        let l = link(s);
        let (tx, rx) = if s == 0 { (l.a, l.b) } else { (l.b, l.a) };
        let d = mesh.card(s).device();
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let st = Mover::state(d, &w, tx).unwrap();
        let counts = [0, 4].map(|o| d.read32(&w, tx.coord(), ring::TX_ACKED + o).unwrap());
        d.free_window(w);
        let d = mesh.card(1 - s).device();
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let r = Mover::state(d, &w, rx).unwrap();
        d.free_window(w);
        assert_eq!(
            (st.error, st.anomalies, r.error, r.received),
            (0, 0, 0, st.sent),
            "link {s}: sender {st:?}, receiver {r:?}"
        );
        let last = if st.issued == 0 { st.sent - 1 } else { st.sent };
        assert_eq!(counts, [last; 2], "link {s}'s counts: {st:?}");
        sent[s] = last;
    }
    sent
}

/// A traced chain of exchanges whose numbers cross the wrap: replayed metered (first numbers and
/// counts across 0), replayed again, then streamed through a 4-slot ring twice -- bit for bit
/// every time, and every end clean, each sender's `SENT` advanced by exactly what was sent.
#[test]
fn a_traced_chain_replays_twice_metered_and_streamed_across_the_wrap() {
    const CHAIN: usize = 6;
    const COLS: usize = 2048;
    // The capture's exchanges run too (30 transfers a sender: 5 a row of 2,048): starts 35 and
    // 36 short of the wrap leave each sender a few short of it, so the metered replay crosses.
    const STARTS: [u32; 2] = [0xFFFF_FFDD, 0xFFFF_FFDC];
    with_mesh(Some(STARTS), |mesh| {
        let after_proof = all_ends_clean(mesh);
        assert_eq!(after_proof, STARTS, "the proof is no transfer of a window");
        let x = [fractions(60, COLS), fractions(61, COLS)];
        let start: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, COLS).unwrap())
            .collect();
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        let mut cur = [start[0].clone(), start[1].clone()];
        for _ in 0..CHAIN {
            cur = mesh.exchange([&cur[0], &cur[1]]).unwrap();
        }
        let trace = mesh.end_trace().unwrap();
        let check = |mesh: &mut Mesh<LibTtsim<'_>>, cur: &[DramTensor; 2], what: &str| {
            for c in 0..2 {
                let got = mesh.card(c).download(&cur[c]).unwrap();
                assert_eq!(bits(&got), bits(&x[c]), "{what}: card {c}");
            }
        };
        let before = all_ends_clean(mesh);
        let m = mesh.replay_metered(&trace).unwrap();
        check(mesh, &cur, "metered replay");
        assert!(m.numbered(), "{:?}", m.sent);
        assert_eq!(m.first_seq, before.map(|n| n.wrapping_add(1)));
        let after = all_ends_clean(mesh);
        for s in 0..2 {
            assert!(
                after[s] < before[s],
                "sender {s} crossed the wrap: {before:?} -> {after:?}"
            );
            assert_eq!(before[s].wrapping_add(m.sent[s]), after[s]);
        }
        let per = m.sent;
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
        check(mesh, &cur, "second replay");
        let again = all_ends_clean(mesh);
        assert_eq!([0, 1].map(|s| after[s].wrapping_add(per[s])), again);
        probe_stream(Some(4), None, 0);
        for k in 0..2 {
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            check(mesh, &cur, &format!("streamed replay {k}"));
        }
        probe_stream(None, None, 0);
        for (c, s) in mesh.stream_stats().iter().enumerate() {
            let s = s.expect("streamed");
            assert!(s.entries > 4, "card {c}: {s:?}: more entries than slots");
        }
        let last = all_ends_clean(mesh);
        assert_eq!([0, 1].map(|s| again[s].wrapping_add(2 * per[s])), last);
    });
}

/// In a running mesh, a record out of sequence reaching card 1's receiver of link 0 (as an earlier
/// session's would): that E1 stops and writes `ANOMALY_ABORT` into card 1's unit 0, so card 1's
/// exchange wait fails at once with that code rather than waiting out its deadline; the sync
/// names the E1, its code and its numbers, and the mesh refuses the next exchange by name.
#[test]
fn an_anomaly_ends_the_exchange_with_its_code() {
    with_mesh(None, |mesh| {
        let x = [fractions(70, 1024), fractions(71, 1024)];
        let t: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, 1024).unwrap())
            .collect();
        let got = mesh.exchange([&t[0], &t[1]]).unwrap();
        mesh.sync().unwrap();
        for c in 0..2 {
            let r = mesh.card(c).download(&got[c]).unwrap();
            assert_eq!(bits(&r), bits(&x[1 - c]), "card {c} before the anomaly");
        }
        let l = link(0);
        let received = {
            let d = mesh.card(1).device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let st = Mover::state(d, &w, l.b).unwrap();
            d.free_window(w);
            st.received
        };
        let skip = received + 2;
        inject_at(mesh, 0, 0, record_at(received + 1), &window_record(skip));
        let began = std::time::Instant::now();
        let r = mesh.exchange([&t[0], &t[1]]).and_then(|_| mesh.sync());
        let took = began.elapsed();
        let why = match r {
            Err(MeshError::Anomaly { card: 1, why }) => why,
            other => panic!("an anomaly not named: {other:?}"),
        };
        eprintln!("the exchange ended after {took:?}: {why}");
        assert!(
            why.contains(&format!(
                "link 0's receiver on card 1 stopped with code {} (RECORD_SEQ), expected {:#x}, \
                 got {skip:#x}",
                mover::error::RECORD_SEQ,
                received + 1
            )),
            "{why}"
        );
        assert!(
            why.contains("its unit 0's waits cancelled (ANOMALY_ABORT)"),
            "{why}"
        );
        assert!(
            why.contains(&format!("{}", mover::ANOMALY_ABORT))
                || why.contains(&format!("{:#x}", mover::ANOMALY_ABORT)),
            "card 1's wait failed with the E1's code: {why}"
        );
        let abort = {
            let s = mesh.card(1);
            let words = s.tile();
            let d = s.device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let v = d.read32(&w, words, tt_isa::dataflow::ABORT).unwrap();
            d.free_window(w);
            v
        };
        assert_eq!(abort, mover::ANOMALY_ABORT, "card 1's unit 0 abort word");
        match mesh.exchange([&t[0], &t[1]]) {
            Err(MeshError::Stopped { why }) => assert!(why.contains("E1 anomaly"), "{why}"),
            other => panic!("an exchange after the anomaly: {other:?}"),
        }
    });
}

/// A mesh's window (`tt_kernels::mesh`).
const DEPTH: u32 = 4;

/// Where transfer `n`'s record lands in a window of [`DEPTH`].
fn record_at(n: u32) -> u64 {
    ring::RX_RECORDS + u64::from(n.wrapping_sub(1) % DEPTH) * ring::RECORD_BYTES
}

/// A window's whole record of transfer `n`: one piece of 64 bytes, no signal.
fn window_record(n: u32) -> [u32; 8] {
    [n, 80, queue::VECTORED, 1, 64, 0, 0, n]
}

/// A window from a to b on link 0 whose session starts at `start`, and an abort tile named at each
/// end; `sent` transfers of 64 bytes sent and acknowledged.
fn window_after(
    (a, wa): (&mut Dev<'_>, &Window),
    (b, wb): (&mut Dev<'_>, &Window),
    sent: u32,
) -> Mover {
    let l = link(0);
    let image = tt_firmware_images::ETH_E1;
    let mut m = Mover::start_one_way(a, wa, b, wb, l, image, Niu::Noc1, Dir::AToB, DEPTH).unwrap();
    let t = tensix(ABORT_AT.0, ABORT_AT.1);
    for at in [tt_isa::dataflow::ABORT & !15, tt_isa::dm::CREDITS] {
        a.write_fenced(wa, t, at, &[0; 16]).unwrap();
        b.write_fenced(wb, t, at, &[0; 16]).unwrap();
    }
    Mover::set_abort_tile(a, wa, l.a, Some(t)).unwrap();
    Mover::set_abort_tile(b, wb, l.b, Some(t)).unwrap();
    if sent != 0 {
        let list: Vec<Entry> = (0..sent)
            .map(|i| Entry::Pieces {
                pieces: vec![Piece {
                    src: Source::Tensix(tensix(3, 4), 0x9_0000 + i * 64),
                    dst: Dest::Tensix(tensix(6, 7), 0xA_0000 + i * 64),
                    len: 64,
                }],
                signal: Signal::Tensix(t, tt_isa::dm::CREDITS as u32),
            })
            .collect();
        m.load_entries(a, wa, Dir::AToB, Doorbell::Ready, &list, 0)
            .unwrap();
        m.ring(a, wa, Dir::AToB, sent).unwrap();
        m.wait_word(b, wb, l.b, t, tt_isa::dm::CREDITS, sent)
            .unwrap();
        a.tick(300_000);
    }
    m
}

/// An earlier session's record, transfer 5 whole with its data in its slot, reaching a window's
/// receiver before anything of this session: a session started anywhere else stops
/// (`RECORD_SEQ`, abort written, nothing written out). Negative control: a session started where
/// the earlier one stood takes it as its own and writes its data out, which is what a window whose
/// every session starts at the same count does.
#[test]
fn a_window_stops_an_old_sessions_record_that_an_equal_start_takes() {
    const OLD: u32 = 5;
    // The same place: slots repeat every `DEPTH`.
    const OTHER: u32 = 0x5EED_0004;
    for (start, taken) in [(OTHER, false), (OLD - 1, true)] {
        in_two_chips(Some([start, 0x77]), |a, wa, b, wb| {
            let l = link(0);
            let m = window_after((a, wa), (b, wb), 0);
            assert_eq!(m.start_seq(Dir::AToB), start);
            assert_eq!(record_at(start + 1), record_at(OLD));
            let (x, y, addr) = DST;
            let to = tensix(x, y);
            b.write_fenced(wb, to, u64::from(addr), &[0xEE; 64])
                .unwrap();
            let data = pattern(64, 9);
            let piece = queue::piece_words(0, 0, queue::xy(x, y), addr, 0, 64);
            let slot: Vec<u32> = data
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .chain(piece)
                .collect();
            inject(a, wa, l.a, queue::window_slot(DEPTH, OLD), &slot);
            inject(a, wa, l.a, record_at(OLD), &window_record(OLD));
            let got = read(b, wb, to, u64::from(addr), 64);
            let st = Mover::state(b, wb, l.b).unwrap();
            let t = tensix(ABORT_AT.0, ABORT_AT.1);
            let abort = b.read32(wb, t, tt_isa::dataflow::ABORT).unwrap();
            if taken {
                assert_eq!((st.error, st.received, abort), (0, OLD, 0), "{st:?}");
                assert_eq!(got, data, "the control forwards it");
            } else {
                assert_eq!(
                    (st.error, st.anomalies, st.anomaly, st.received, abort),
                    (
                        mover::error::RECORD_SEQ,
                        1,
                        [start + 1, OLD],
                        start,
                        mover::ANOMALY_ABORT
                    ),
                    "{st:?}"
                );
                assert_eq!(got, [0xEE; 64], "nothing forwarded");
            }
        });
    }
}

/// A window's sender after three transfers acknowledged takes neither a count that falls, nor one
/// past what it sent, nor more written out than landed (`ACK_SEQ`, abort written); the counts it
/// has, come again, are idle and the link runs on. Negative control: the unchecked image
/// (`PROBE_LEGACY_ACCEPT`) takes a count past what it sent and goes on.
#[test]
fn a_window_takes_only_the_counts_of_what_it_sent() {
    const START: u32 = 0x5EED_0001;
    const SENT: u32 = START + 3;
    // Written out, landed; what the anomaly names; checked.
    let cases = [
        ([SENT - 1, SENT - 1], Some(SENT - 1), true),
        ([1, 1], Some(1), true),
        ([SENT + 1, SENT + 1], Some(SENT + 1), true),
        ([SENT, SENT + 1], Some(SENT + 1), true),
        ([SENT + 1, SENT], Some(SENT + 1), true),
        ([SENT, SENT - 1], Some(SENT - 1), true),
        ([SENT, SENT], None, true),
        ([SENT + 1, SENT + 1], None, false),
    ];
    for (counts, named, checked) in cases {
        in_two_chips(Some([START, 0x77]), |a, wa, b, wb| {
            let l = link(0);
            let m = window_after((a, wa), (b, wb), 3);
            assert_eq!(m.queue_issued(a, wa, Dir::AToB).unwrap(), 3);
            if !checked {
                a.write32(wa, l.a.coord(), mover::PROBE_LEGACY_ACCEPT, 1)
                    .unwrap();
            }
            inject(b, wb, l.b, ring::TX_ACKED, &[counts[0], counts[1], 0, 0]);
            let st = Mover::state(a, wa, l.a).unwrap();
            let t = tensix(ABORT_AT.0, ABORT_AT.1);
            let abort = a.read32(wa, t, tt_isa::dataflow::ABORT).unwrap();
            match named {
                Some(got) => assert_eq!(
                    (st.error, st.anomalies, st.anomaly, abort),
                    (mover::error::ACK_SEQ, 1, [SENT, got], mover::ANOMALY_ABORT),
                    "{counts:x?}: {st:?}"
                ),
                None => {
                    let beat = st.heartbeat;
                    a.tick(100_000);
                    let on = Mover::state(a, wa, l.a).unwrap();
                    assert_eq!((on.error, on.anomalies, abort), (0, 0, 0), "{on:?}");
                    assert_ne!(on.heartbeat, beat, "still running");
                }
            }
        });
    }
}

/// A mesh end's state: link `l`'s end on card `card` (card 0 at each link's `a`).
fn end_state(mesh: &mut Mesh<LibTtsim<'_>>, l: usize, card: usize) -> tt_kernels::link::EndState {
    let end = if card == 0 { link(l).a } else { link(l).b };
    let d = mesh.card(card).device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let st = Mover::state(d, &w, end).unwrap();
    d.free_window(w);
    st
}

/// Card `card`'s unit 0 abort word.
fn abort_word(mesh: &mut Mesh<LibTtsim<'_>>, card: usize) -> u32 {
    let s = mesh.card(card);
    let words = s.tile();
    let d = s.device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let v = d.read32(&w, words, tt_isa::dataflow::ABORT).unwrap();
    d.free_window(w);
    v
}

/// TT-link-write `words` from link `l`'s end on card `card` (its E1 idle) to `to` at the other end.
fn inject_at(mesh: &mut Mesh<LibTtsim<'_>>, l: usize, card: usize, to: u64, words: &[u32]) {
    let end = if card == 0 { link(l).a } else { link(l).b };
    let d = mesh.card(card).device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    inject(d, &w, end, to, words);
    d.free_window(w);
}

/// One exchange of a row a card, synced and checked bit for bit: the mesh works.
fn exchange_ok(mesh: &mut Mesh<LibTtsim<'_>>) {
    // Rows of its own: a later exchange may land where these did, over what they left.
    let x = [fractions(70, 1024), fractions(71, 1024)];
    let t: Vec<DramTensor> = (0..2)
        .map(|c| mesh.card(c).upload(&x[c], 1, 1024).unwrap())
        .collect();
    let got = mesh.exchange([&t[0], &t[1]]).unwrap();
    mesh.sync().unwrap();
    for c in 0..2 {
        let r = mesh.card(c).download(&got[c]).unwrap();
        assert_eq!(bits(&r), bits(&x[1 - c]), "card {c} before the anomaly");
    }
}

/// Known limit 1: an anomaly while no exchange waits, its abort then cleared by a paired packet
/// on that unit (a product on card 1 starts with `dataflow::initialize`). The next exchange's
/// wait on card 1 is no longer cancelled -- it waits out its deadline -- but it never completes
/// with data (the stopped receiver forwards nothing), and the sync is still named from the
/// stopped E1: `RECORD_SEQ`, its numbers, and that the unit was not aborted.
#[test]
fn an_abort_cleared_by_a_later_packet_still_ends_the_exchange_named() {
    with_mesh(None, |mesh| {
        let x = [fractions(80, 1024), fractions(81, 1024)];
        let t: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, 1024).unwrap())
            .collect();
        exchange_ok(mesh);
        let received = end_state(mesh, 0, 1).received;
        let skip = received + 2;
        inject_at(mesh, 0, 0, record_at(received + 1), &window_record(skip));
        assert_eq!(
            abort_word(mesh, 1),
            mover::ANOMALY_ABORT,
            "aborted while idle"
        );
        // A paired packet on card 1's unit 0 clears the abort word as it starts.
        let (m, k, n) = (64, 64, 64);
        let s = mesh.card(1);
        let a = s.upload(&fractions(82, m * k), m, k).unwrap();
        let b = s.upload(&fractions(83, k * n), k, n).unwrap();
        let p = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                400_000 * 40,
            )
            .unwrap();
        s.sync().unwrap();
        let _ = p;
        assert_eq!(
            abort_word(mesh, 1),
            0,
            "the product's pair cleared the abort"
        );
        let began = std::time::Instant::now();
        let got = mesh.exchange([&t[0], &t[1]]).unwrap();
        let r = mesh.sync();
        eprintln!("ended after {:?}: {r:?}", began.elapsed());
        let why = match r {
            Err(MeshError::Anomaly { card: 1, why }) => why,
            other => panic!("the exchange after a cleared abort: {other:?}"),
        };
        assert!(
            why.contains(&format!(
                "link 0's receiver on card 1 stopped with code {} (RECORD_SEQ), expected {:#x}, \
                 got {skip:#x}",
                mover::error::RECORD_SEQ,
                received + 1
            )) && why.contains("none of its units aborted"),
            "{why}"
        );
        let r = mesh.card(1).download(&got[1]).unwrap();
        assert_ne!(bits(&r), bits(&x[0]), "card 1 never got card 0's row");
        assert_eq!(
            end_state(mesh, 0, 1).received,
            received,
            "nothing forwarded"
        );
    });
}

/// Known limit 2: an `ACK_SEQ` (an acknowledgement ahead of card 1's send) stops card 1's
/// sender, which aborts card 1's unit 0 but cannot tell card 0. Card 0's next exchange waits for
/// card 1's sends that never come: it waits out its deadline, never completes with card 1's
/// data, and its sync is named from card 1's stopped sender; card 1's own sync is named too, by
/// its abort.
#[test]
fn an_ack_anomaly_the_partner_is_not_told_of_still_ends_its_exchange_named() {
    with_mesh(None, |mesh| {
        let x = [fractions(90, 1024), fractions(91, 1024)];
        let t: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, 1024).unwrap())
            .collect();
        exchange_ok(mesh);
        // Link 1 carries card 1's sends: its sender is link 1's end on card 1.
        let sender = end_state(mesh, 1, 1);
        let ahead = all_ends_clean(mesh)[1] + 1;
        inject_at(mesh, 1, 0, ring::TX_ACKED, &[ahead, ahead, 0, 0]);
        let st = end_state(mesh, 1, 1);
        assert_eq!(
            (st.error, st.anomalies, st.anomaly),
            (mover::error::ACK_SEQ, 1, [sender.sent, ahead]),
            "{st:?}"
        );
        assert_eq!(abort_word(mesh, 1), mover::ANOMALY_ABORT, "card 1 aborted");
        assert_eq!(abort_word(mesh, 0), 0, "card 0 not told");
        let began = std::time::Instant::now();
        let got = mesh.exchange([&t[0], &t[1]]).unwrap();
        let r = mesh.sync();
        eprintln!("card 0 ended after {:?}: {r:?}", began.elapsed());
        let why = match r {
            Err(MeshError::Anomaly { card: 0, why }) => why,
            other => panic!("card 0's exchange after card 1's sender stopped: {other:?}"),
        };
        assert!(
            why.contains(&format!(
                "link 1's sender on card 1 stopped with code {} (ACK_SEQ), expected {:#x}, got \
                 {ahead:#x}",
                mover::error::ACK_SEQ,
                sender.sent
            )) && why.contains("none of its units aborted"),
            "{why}"
        );
        let r = mesh.card(0).download(&got[0]).unwrap();
        assert_ne!(bits(&r), bits(&x[1]), "card 0 never got card 1's row");
        // Card 1's half: its wait cancelled by its abort, and named so.
        match mesh.sync() {
            Err(MeshError::Anomaly { card: 1, why }) => {
                assert!(
                    why.contains("its unit 0's waits cancelled (ANOMALY_ABORT)"),
                    "{why}"
                )
            }
            other => panic!("card 1's exchange after its sender stopped: {other:?}"),
        }
    });
}
