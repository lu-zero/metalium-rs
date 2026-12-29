//! One transfer at a time, from the host's descriptor or the queue: sent, received, and the checks of
//! what the partner says of it.

use super::link::tt_link;
use super::requests::{drain, issue, noc_copy, noc_issue};
use super::{fail, phase, rd, trace, wr, Nic};
use tt_firmware::publish;
use tt_isa::eth::mover::{event, queue};
use tt_isa::eth::{self, mover};
use tt_isa::noc::niu::{Command, Endpoint};

/// One transfer's words, from a host descriptor or a queue entry.
pub(super) struct Transfer {
    pub(super) src: (u32, u32, u32),
    pub(super) len: u32,
    pub(super) dst: (u32, u32, u32),
    /// Record words 5 and 6 (`mover::SIGNAL_VALID`).
    pub(super) signal: (u32, u32),
}

/// The host's send descriptor.
pub(super) fn descriptor() -> Transfer {
    Transfer {
        src: (
            rd(mover::SEND_SRC_X),
            rd(mover::SEND_SRC_Y),
            rd(mover::SEND_SRC_ADDR),
        ),
        len: rd(mover::SEND_LEN),
        dst: (
            rd(mover::SEND_DST_X),
            rd(mover::SEND_DST_Y),
            rd(mover::SEND_DST_ADDR),
        ),
        signal: (0, 0),
    }
}

/// Entry `i` of the queue's list.
pub(super) fn entry(i: u32) -> Transfer {
    let at = queue::LIST + u64::from(i) * queue::ENTRY_BYTES;
    let xy = |w: u32| (w & 0xFF, (w >> 8) & 0xFF);
    let (sx, sy) = xy(rd(at + queue::SRC_XY));
    let (dx, dy) = xy(rd(at + queue::DST_XY));
    Transfer {
        src: (sx, sy, rd(at + queue::SRC_ADDR)),
        len: rd(at + queue::LENGTH),
        dst: (dx, dy, rd(at + queue::DST_ADDR)),
        signal: (rd(at + queue::SIGNAL), rd(at + queue::SIGNAL_ADDR)),
    }
}

/// One piece of a vectored entry: `(src (x, y, addr), stage_off, len, dst
/// (x, y, addr))`, its words ([`queue::piece_words`]) read from `at`.
#[allow(clippy::type_complexity)]
pub(super) fn piece(at: u64) -> ((u8, u8, u32), u32, u32, (u8, u8, u32)) {
    let (sxy, sa, off, len, dxy, da) = queue::piece_of([
        rd(at + queue::PIECE_XY),
        rd(at + queue::PIECE_SRC_ADDR),
        rd(at + queue::PIECE_DST_ADDR),
        rd(at + queue::PIECE_SPAN),
    ]);
    let xy = |w: u32| ((w & 0xFF) as u8, ((w >> 8) & 0xFF) as u8);
    let ((sx, sy), (dx, dy)) = (xy(sxy), xy(dxy));
    ((sx, sy, sa), off, len, (dx, dy, da))
}

/// The checks every piece passes before any of its bytes move.
pub(super) fn check_piece(off: u32, len: u32, room: u32, src: u32, dst: u32) {
    if len == 0 || len % 16 != 0 || off % 16 != 0 || off.checked_add(len).is_none_or(|e| e > room) {
        fail(mover::error::LENGTH);
    }
    if src % 16 != 0 || dst % 16 != 0 {
        fail(mover::error::ALIGNMENT);
    }
}

/// A vectored entry's send: every piece read into the stage at its offset,
/// the pieces appended after `data` bytes, one TT-link transfer of it all.
fn send_vectored(me: Nic, seq: u32, t: &Transfer) {
    trace(event::SEND_PICKUP, seq);
    let (first, n, data) = (t.src.2, t.dst.2, t.len);
    let table = u64::from(n) * queue::PIECE_BYTES;
    // The pieces lie after the list's entries ([`queue::PIECES_AT`], set by
    // the host with the list), inside the descriptors' region.
    let base = u64::from(rd(queue::PIECES_AT));
    let len = u64::from(rd(queue::LEN));
    if n == 0
        || base % 16 != 0
        || base < queue::pieces_at(len as u32)
        || base + (u64::from(first) + u64::from(n)) * queue::PIECE_BYTES > queue::DESCRIPTORS_END
        || data % 16 != 0
        || u64::from(data) + table > u64::from(mover::MAX_LEN)
    {
        fail(mover::error::LENGTH);
    }
    let mut in_flight = 0;
    for i in 0..n {
        let at = base + u64::from(first + i) * queue::PIECE_BYTES;
        let (src, off, len, dst) = piece(at);
        check_piece(off, len, data, src.2, dst.2);
        noc_issue(
            me,
            src,
            mover::TX_STAGE + u64::from(off),
            len,
            true,
            &mut in_flight,
        );
        let to = mover::TX_STAGE + u64::from(data) + u64::from(i) * queue::PIECE_BYTES;
        for w in 0..queue::PIECE_BYTES / 4 {
            wr(to + w * 4, rd(at + w * 4));
        }
    }
    drain(me);
    trace(event::NOC_IN_DONE, seq);
    let total = data + n * queue::PIECE_BYTES as u32;
    tt_link(mover::TX_STAGE, mover::RX_LAND, total);
    trace(event::DATA_SENT, seq);
    let record = [
        seq,
        total,
        queue::VECTORED,
        n,
        data,
        t.signal.0,
        t.signal.1,
        seq,
    ];
    finish_send(seq, &record);
}

/// A vectored record's receive: every piece written from the landing buffer
/// to its destination.
fn receive_vectored(me: Nic, seq: u32, total: u32) {
    let (n, data) = (rd(mover::INBOX + 12), rd(mover::INBOX + 16));
    if u64::from(data) + u64::from(n) * queue::PIECE_BYTES != u64::from(total) {
        fail(mover::error::LENGTH);
    }
    let mut in_flight = 0;
    for i in 0..n {
        let at = mover::RX_LAND + u64::from(data) + u64::from(i) * queue::PIECE_BYTES;
        let (src, off, len, dst) = piece(at);
        check_piece(off, len, data, src.2, dst.2);
        noc_issue(
            me,
            dst,
            mover::RX_LAND + u64::from(off),
            len,
            false,
            &mut in_flight,
        );
    }
    drain(me);
    trace(event::NOC_OUT_DONE, seq);
}

pub(super) fn send(me: Nic, seq: u32, t: &Transfer) {
    if t.src.0 == queue::VECTORED {
        return send_vectored(me, seq, t);
    }
    trace(event::SEND_PICKUP, seq);
    let len = t.len;
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        fail(mover::error::LENGTH);
    }
    let (sx, sy, sa) = t.src;
    if sx != mover::NO_TILE {
        if sa % 16 != 0 {
            fail(mover::error::ALIGNMENT);
        }
        noc_copy(me, (sx as u8, sy as u8, sa), mover::TX_STAGE, len, true);
        trace(event::NOC_IN_DONE, seq);
    }
    tt_link(mover::TX_STAGE, mover::RX_LAND, len);
    trace(event::DATA_SENT, seq);
    let record = [
        seq, len, t.dst.0, t.dst.1, t.dst.2, t.signal.0, t.signal.1, seq,
    ];
    finish_send(seq, &record);
}

/// Send `record` after its data, and publish the send.
fn finish_send(seq: u32, record: &[u32; 8]) {
    for (i, w) in record.iter().enumerate() {
        wr(mover::RECORD_STAGE + i as u64 * 4, *w);
    }
    publish();
    tt_link(
        mover::RECORD_STAGE,
        mover::INBOX,
        mover::RECORD_BYTES as u32,
    );
    trace(event::RECORD_SENT, seq);
    wr(mover::SENT, seq);
    publish();
}

/// The queue's doorbell: [`queue::READY`], or a word of another tile's L1
/// read over the NoC.
pub(super) fn doorbell(me: Nic) -> u32 {
    let x = rd(queue::DOORBELL_X);
    if x == mover::NO_TILE {
        return rd(queue::READY);
    }
    phase(event::DOORBELL);
    let addr = rd(queue::DOORBELL_ADDR);
    let unit = addr & !15;
    let cmd = Command::Read {
        from: Endpoint {
            x: x as u8,
            y: rd(queue::DOORBELL_Y) as u8,
            addr: unit,
        },
        to_local: queue::POLL as u32,
        len: 16,
    };
    issue(me, &cmd, mover::error::ALIGNMENT);
    drain(me);
    publish();
    rd(queue::POLL + u64::from(addr - unit))
}

/// The receiver's signal, once the data it names is written.
pub(super) fn signal(me: Nic, word: u32, addr: u32) {
    if word & mover::SIGNAL_VALID == 0 {
        return;
    }
    if word & mover::SIGNAL_SELF != 0 {
        if !queue::is_self_signal_word(u64::from(addr)) {
            fail(mover::error::SIGNAL);
        }
        wr(u64::from(addr), rd(u64::from(addr)).wrapping_add(1));
    } else {
        let cmd = Command::AtomicIncrement {
            to: Endpoint {
                x: (word & 0xFF) as u8,
                y: ((word >> 8) & 0xFF) as u8,
                addr,
            },
            value: 1,
            ret_local: queue::ATOMIC_RETURN as u32,
        };
        issue(me, &cmd, mover::error::SIGNAL);
        drain(me);
        publish();
        // The old value the increment returned: where this E1 is the word's
        // only incrementer, each is the last plus one.
        let old = rd(queue::ATOMIC_RETURN + u64::from(addr & 0xC));
        let prev = rd(queue::LAST_OLD);
        if rd(queue::SIGNALLED) != 0 && old != prev.wrapping_add(1) {
            let n = rd(queue::ANOMALIES);
            if n == 0 {
                wr(queue::ANOMALY_PREV, prev);
                wr(queue::ANOMALY_OLD, old);
            }
            wr(queue::ANOMALIES, n.wrapping_add(1));
        }
        wr(queue::LAST_OLD, old);
    }
    wr(queue::SIGNALLED, rd(queue::SIGNALLED).wrapping_add(1));
}

/// A negative control's image: an anomaly taken as the image before the
/// checks took it ([`mover::PROBE_LEGACY_ACCEPT`]). Read on that path only.
#[cold]
pub(super) fn legacy() -> bool {
    rd(mover::PROBE_LEGACY_ACCEPT) != 0
}

/// A record or acknowledgement out of sequence (`code`): counted
/// ([`queue::ANOMALIES`]) and its `[expected, got]` written over whatever
/// signal anomaly the words held (this one stops E1: it is the last), then this card's
/// waits cancelled -- [`mover::ANOMALY_ABORT`] written once into the
/// `dataflow::ABORT` word of the tile the host named ([`mover::ABORT_TILE`]),
/// if it named one -- and E1 stops with `code` in `ERROR`. Nothing it carried
/// is forwarded or taken.
#[cold]
#[inline(never)]
pub(super) fn anomaly(me: Nic, code: u32, expected: u32, got: u32) -> ! {
    wr(queue::ANOMALY_PREV, expected);
    wr(queue::ANOMALY_OLD, got);
    wr(queue::ANOMALIES, rd(queue::ANOMALIES).wrapping_add(1));
    let tile = rd(mover::ABORT_TILE);
    if tile & mover::SIGNAL_VALID != 0 {
        let at = tt_isa::dataflow::ABORT as u32;
        let from = mover::ABORT_STAGE as u32 + (at & 15);
        wr(u64::from(from), mover::ANOMALY_ABORT);
        publish();
        let cmd = Command::Write {
            from_local: from,
            to: Endpoint {
                x: (tile & 0xFF) as u8,
                y: ((tile >> 8) & 0xFF) as u8,
                addr: at,
            },
            len: 4,
        };
        issue(me, &cmd, code);
        drain(me);
    }
    fail(code)
}

pub(super) fn receive(me: Nic, seq: u32) {
    trace(event::RECORD_SEEN, seq);
    let len = rd(mover::INBOX + 4);
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        fail(mover::error::LENGTH);
    }
    // Every data packet was accepted before the record (TT-link is in order);
    // once none of the RX queue's writes are outstanding, all of them are in
    // L1. Bounded, so a queue that never drains is reported, not hung on.
    if rd(mover::LANDING_WAIT) != 0 {
        let outstanding = eth::rxq_base(eth::DATA_QUEUE) + eth::rxq::OUTSTANDING_WR_CNT;
        let mut tries = 0u32;
        while rd(outstanding) != 0 {
            tries += 1;
            if tries > 10_000_000 {
                fail(mover::error::LANDING);
            }
        }
    }
    trace(event::LANDED, seq);
    let (dx, dy, da) = (
        rd(mover::INBOX + 8),
        rd(mover::INBOX + 12),
        rd(mover::INBOX + 16),
    );
    if dx == queue::VECTORED {
        receive_vectored(me, seq, len);
    } else if dx != mover::NO_TILE {
        if da % 16 != 0 {
            fail(mover::error::ALIGNMENT);
        }
        noc_copy(me, (dx as u8, dy as u8, da), mover::RX_LAND, len, false);
        trace(event::NOC_OUT_DONE, seq);
    }
    // The data's writes have been acknowledged (`noc_copy` waits), so the
    // signal, a separate request, cannot overtake them.
    signal(me, rd(mover::INBOX + 20), rd(mover::INBOX + 24));
    wr(mover::RECEIVED, seq);
    for i in 0..4u64 {
        wr(mover::ACK_STAGE + i * 4, if i == 0 { seq } else { 0 });
    }
    publish();
    tt_link(mover::ACK_STAGE, mover::ACK, 16);
    trace(event::ACK_SENT, seq);
}
