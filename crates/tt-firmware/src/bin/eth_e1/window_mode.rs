//! Window mode (`tt_isa::eth::mover::queue::WINDOW`, `docs/guide/multi-card.md`).

use super::link::{txq_free, txq_idle, txq_send};
use super::requests::{drain, drain_id, issue, issue_as, txn, BATCH_REQUESTS};
use super::ring_mode::COMMANDS_A_PASS;
use super::transfer::{anomaly, check_piece, entry, legacy, piece};
use super::{fail, rd, reached, stamp, wr, Nic, TXN};
use tt_firmware::{noc, publish};
use tt_isa::eth::mover::{event, queue, ring};
use tt_isa::eth::{self, mover};
use tt_isa::noc::niu::{Command, Endpoint, TxnId, MAX_REQUEST_BYTES};

/// A transfer the sender holds in its slot: its bytes with the pieces after them, its data's bytes,
/// its pieces and its signal.
#[derive(Copy, Clone, Default)]
struct Held {
    total: u32,
    data: u32,
    pieces: u32,
    signal: [u32; 2],
}

/// A transfer whose pieces are being asked for, reads or writes: `next` of `pieces` lies at `table`,
/// `done` bytes of it asked for, and `in_flight` requests out since the ID was last seen idle.
#[derive(Clone, Copy, Default)]
struct Moving {
    table: u64,
    pieces: u32,
    next: u32,
    done: u32,
    in_flight: u32,
}

/// An end's window. The sender's counts (`filled`: every read asked for; `sent`: on the wire;
/// `landed` and `acked`: in the partner's slots, and written out of them, as it says) and the
/// receiver's (`seen`: records; `taken`: its data in L1; `issued`: every write asked for; `done`:
/// written out) are transfer numbers. An end is one or the other, so the two share the slots.
///
/// The numbers go on from the session's random start (`SENT`, the partner's `RECEIVED`). The queue's
/// own words, its doorbell, bound and `ISSUED`, count transfers: number `zero + k` is the `k`th.
///
/// The NIU takes a request only once it has room for its data (~0.25 us for 16 KiB), so no step
/// waits for it: one that finds it busy goes on with the queue and the acknowledgements
/// ([`Window::ask`]). Small requests never find it busy, so a pass also stops after
/// [`REQUESTS_A_PASS`] of them while another transfer is under way or the sender is owed a count.
pub(super) struct Window {
    depth: u32,
    zero: u32,
    filled: u32,
    sent: u32,
    landed: u32,
    acked: u32,
    held: [Held; queue::WINDOW_MAX as usize],
    /// Transfer `filled + 1` (a sender) or `issued + 1` (a receiver), begun and not all asked for.
    moving: Option<Moving>,
    /// Bytes of transfer `sent + 1` on the queue, and whether only its record is left.
    off: u32,
    record: bool,
    /// The doorbell as last read, and whether a read of it is on its way.
    bell: u32,
    bell_read: bool,
    seen: u32,
    taken: u32,
    issued: u32,
    done: u32,
    /// `[done, taken]` as the sender was last told.
    told: [u32; 2],
    /// The signals owed for transfers done, all to one word: `[word, address, how many]`; and
    /// `[address, how many]` of those on their way there.
    owed: [u32; 3],
    signalling: [u32; 2],
}

/// Slot `n`'s requests have an ID of their own; the remote doorbell's read another.
fn window_txn(w: &Window, n: u32) -> TxnId {
    txn(u32::from(ring::WRITE_TXN_BASE) + n.wrapping_sub(1) % w.depth)
}

const BELL_TXN: u32 = ring::READ_TXN_BASE as u32;

/// Requests of one transfer issued before a pass looks at the others again. Issuing 64 KiB in tiles of
/// 4 KiB at once kept the transfer before it, already read, from the queue for 2 us.
const REQUESTS_A_PASS: u32 = 4;

impl Window {
    pub(super) fn new() -> Option<Window> {
        let depth = rd(queue::WINDOW);
        if !queue::is_window(depth) {
            fail(mover::error::RING);
        }
        if depth == 0 {
            return None;
        }
        let (sent, received) = (rd(mover::SENT), rd(mover::RECEIVED));
        let issued = rd(queue::ISSUED);
        Some(Window {
            depth,
            zero: sent.wrapping_sub(issued),
            filled: sent,
            sent,
            landed: sent,
            acked: sent,
            held: [Held::default(); queue::WINDOW_MAX as usize],
            moving: None,
            off: 0,
            record: false,
            bell: issued,
            bell_read: false,
            seen: received,
            taken: received,
            issued: received,
            done: received,
            told: [received; 2],
            owed: [0; 3],
            signalling: [0; 2],
        })
    }

    /// Transfer `n`'s place. A window's depth is a power of two (`queue::is_window`): a mask, for a
    /// session's numbers are large and a remainder of a large number is slow.
    fn at(&self, n: u32) -> usize {
        (n.wrapping_sub(1) & (self.depth - 1)) as usize
    }

    fn record_at(&self, base: u64, n: u32) -> u64 {
        base + self.at(n) as u64 * ring::RECORD_BYTES
    }

    /// Nothing in flight: every request answered, the queue idle.
    pub(super) fn quiesce(&self, me: Nic) {
        for n in 1..=self.depth {
            drain_id(me, window_txn(self, n));
        }
        drain_id(me, txn(BELL_TXN));
        drain(me);
        txq_idle();
    }

    /// Whether the doorbell has rung for the queue's `n`th transfer. A word in another tile is read without
    /// waiting for it: the transfers under way go on meanwhile.
    fn rung(&mut self, me: Nic, n: u32) -> bool {
        if reached(self.bell, n) {
            return true;
        }
        let x = rd(queue::DOORBELL_X);
        if x == mover::NO_TILE {
            self.bell = rd(queue::READY);
            return reached(self.bell, n);
        }
        let addr = rd(queue::DOORBELL_ADDR);
        let unit = addr & !15;
        if self.bell_read {
            if noc::outstanding(me.niu, txn(BELL_TXN)) != 0 {
                return false;
            }
            publish();
            self.bell = rd(queue::POLL + u64::from(addr - unit));
            self.bell_read = false;
            if reached(self.bell, n) {
                return true;
            }
        }
        let cmd = Command::Read {
            from: Endpoint {
                x: x as u8,
                y: rd(queue::DOORBELL_Y) as u8,
                addr: unit,
            },
            to_local: queue::POLL as u32,
            len: 16,
        };
        issue_as(me, &cmd, txn(BELL_TXN));
        self.bell_read = true;
        false
    }

    /// The partner's two counts: written out, which frees landing slots, and landed, which frees
    /// stages (TT-link reads them no more). Each only rises, never past what was sent, and no
    /// transfer is written out before it landed: read in that order, a pair that came between the
    /// reads holds to it too. Any other pair would free a slot in use: an anomaly.
    fn acknowledged(&mut self, me: Nic, tracing: bool) {
        let acked = rd(ring::TX_ACKED);
        let landed = rd(ring::TX_ACKED + 4);
        if acked == self.acked && landed == self.landed {
            return;
        }
        let past = |n: u32| n.wrapping_sub(self.acked);
        let in_order = past(acked) <= past(landed)
            && past(landed) >= past(self.landed)
            && past(landed) <= past(self.sent);
        if !in_order && !legacy() {
            let got = if acked != self.acked { acked } else { landed };
            anomaly(me, mover::error::ACK_SEQ, self.landed, got);
        }
        stamps(tracing, event::ACK_SEEN, self.acked, acked);
        self.acked = acked;
        self.landed = landed;
    }

    /// Ask for the reads of every transfer that may go and has a free slot, as the NIU takes them.
    fn fill(&mut self, me: Nic, tracing: bool) {
        self.acknowledged(me, tracing);
        let len = rd(queue::LEN);
        if len == 0 {
            // The host loads a list while the end is idle, its doorbell perhaps another word: what
            // was read of the last one says nothing of it.
            if self.bell_read {
                drain_id(me, txn(BELL_TXN));
                self.bell_read = false;
            }
            self.bell = self.filled.wrapping_sub(self.zero);
            return;
        }
        if len > queue::MAX {
            fail(mover::error::LENGTH);
        }
        loop {
            let n = self.filled.wrapping_add(1);
            if self.moving.is_none() {
                let (limit, count) = (rd(queue::LIMIT), n.wrapping_sub(self.zero));
                if self.filled.wrapping_sub(self.landed) >= self.depth
                    || (limit != 0 && !reached(limit, count))
                    || !self.rung(me, count)
                {
                    return;
                }
                stamp(tracing, event::SEND_PICKUP, n);
                self.begin_read(n, len);
            }
            if !self.ask(me, n, true) {
                return;
            }
            self.filled = n;
        }
    }

    /// Check transfer `n`'s entry, of a list of `len`, and make it the one whose reads are asked for.
    fn begin_read(&mut self, n: u32, len: u32) {
        let count = self.filled.wrapping_sub(self.zero);
        let t = entry(count.wrapping_sub(rd(queue::BASE)) % len);
        let (first, pieces, data) = (t.src.2, t.dst.2, t.len);
        let base = u64::from(rd(queue::PIECES_AT));
        let table = u64::from(pieces) * queue::PIECE_BYTES;
        if t.src.0 != queue::VECTORED
            || pieces == 0
            || base % 16 != 0
            || base < queue::pieces_at(len)
            || base + (u64::from(first) + u64::from(pieces)) * queue::PIECE_BYTES
                > queue::DESCRIPTORS_END
            || data % 16 != 0
            || u64::from(data) + table > u64::from(queue::window_slot_bytes(self.depth))
        {
            fail(mover::error::LENGTH);
        }
        self.held[self.at(n)] = Held {
            total: data + table as u32,
            data,
            pieces,
            signal: [t.signal.0, t.signal.1],
        };
        self.moving = Some(Moving {
            table: base + u64::from(first) * queue::PIECE_BYTES,
            pieces,
            ..Moving::default()
        });
    }

    /// Hand the NIU the next requests of the transfer being moved, `n`, for as long as it takes them:
    /// reads into its slot (`into_local`), each piece laid after the data on the way, or writes out
    /// of it. Whether all are asked for; `false` leaves the rest to a later pass.
    fn ask(&mut self, me: Nic, n: u32, into_local: bool) -> bool {
        let Some(mut m) = self.moving else {
            return true;
        };
        let (slot, id) = (queue::window_slot(self.depth, n), window_txn(self, n));
        let data = self.held[self.at(n)].data;
        let ctrl = me.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
        let others = match into_local {
            true => self.record || self.sent != self.filled,
            false => self.done != self.issued || self.told != [self.done, self.taken],
        };
        let mut left = if others { REQUESTS_A_PASS } else { u32::MAX };
        while m.next < m.pieces {
            let at = m.table + u64::from(m.next) * queue::PIECE_BYTES;
            let (src, off, len, dst) = piece(at);
            if m.done == 0 {
                check_piece(off, len, data, src.2, dst.2);
                if into_local {
                    let to = slot + u64::from(data) + u64::from(m.next) * queue::PIECE_BYTES;
                    for w in 0..queue::PIECE_BYTES / 4 {
                        wr(to + w * 4, rd(at + w * 4));
                    }
                }
            }
            while m.done < len {
                // An ID's count of requests out is 8 bits: see it idle before it could pass them.
                if m.in_flight >= BATCH_REQUESTS && noc::outstanding(me.niu, id) == 0 {
                    m.in_flight = 0;
                }
                if left == 0 || m.in_flight >= BATCH_REQUESTS || rd(ctrl) & 1 != 0 {
                    self.moving = Some(m);
                    return false;
                }
                let bytes = (len - m.done).min(MAX_REQUEST_BYTES);
                let local = (slot + u64::from(off + m.done)) as u32;
                let (x, y, addr) = if into_local { src } else { dst };
                let remote = Endpoint {
                    x,
                    y,
                    addr: addr + m.done,
                };
                let cmd = match into_local {
                    true => Command::Read {
                        from: remote,
                        to_local: local,
                        len: bytes,
                    },
                    false => Command::Write {
                        from_local: local,
                        to: remote,
                        len: bytes,
                    },
                };
                issue_as(me, &cmd, id);
                left -= 1;
                m.in_flight += 1;
                m.done += bytes;
            }
            m.next += 1;
            m.done = 0;
        }
        self.moving = None;
        true
    }

    /// Give the queue, which is free, the sender's next command: a record owed, or the next bytes
    /// of the next transfer whose reads have landed. Whether there was one.
    fn send(&mut self, me: Nic, tracing: bool) -> bool {
        let n = self.sent.wrapping_add(1);
        if self.record {
            txq_send(
                self.record_at(ring::TX_RECORDS, n),
                self.record_at(ring::RX_RECORDS, n),
                ring::RECORD_BYTES as u32,
            );
            self.record = false;
            self.sent = n;
            stamp(tracing, event::RECORD_SENT, n);
            wr(mover::SENT, n);
            wr(queue::ISSUED, n.wrapping_sub(self.zero));
            return true;
        }
        // Its landing slot, and its record's, are free once the partner has written them out.
        if self.sent == self.filled || self.sent.wrapping_sub(self.acked) >= self.depth {
            return false;
        }
        if self.off == 0 {
            if noc::outstanding(me.niu, window_txn(self, n)) != 0 {
                return false;
            }
            stamp(tracing, event::NOC_IN_DONE, n);
            // The pieces laid after the data are in L1 before the queue reads them.
            publish();
        }
        let held = self.held[self.at(n)];
        let slot = queue::window_slot(self.depth, n);
        let chunk = (held.total - self.off).min(mover::TT_LINK_CHUNK);
        let at = slot + u64::from(self.off);
        txq_send(at, at, chunk);
        self.off += chunk;
        if self.off < held.total {
            return true;
        }
        self.off = 0;
        stamp(tracing, event::DATA_SENT, n);
        let at = self.record_at(ring::TX_RECORDS, n);
        let [signal, addr] = held.signal;
        let record = [
            n,
            held.total,
            queue::VECTORED,
            held.pieces,
            held.data,
            signal,
            addr,
            n,
        ];
        for (k, v) in record.iter().enumerate() {
            wr(at + k as u64 * 4, *v);
        }
        publish();
        self.record = true;
        true
    }

    /// Add what is owed to its word, without waiting for the addition: the next one waits for it.
    /// One addition for all the transfers done meanwhile. As [`signal`], the old value it returns is
    /// checked: this E1 alone adds to the word.
    fn signal(&mut self, me: Nic) {
        if self.signalling[1] != 0 {
            if noc::outstanding(me.niu, TXN) != 0 {
                return;
            }
            publish();
            let [addr, n] = self.signalling;
            let old = rd(queue::ATOMIC_RETURN + u64::from(addr & 0xC));
            let prev = rd(queue::LAST_OLD);
            if rd(queue::SIGNALLED) != 0 && old != prev.wrapping_add(1) {
                let anomalies = rd(queue::ANOMALIES);
                if anomalies == 0 {
                    wr(queue::ANOMALY_PREV, prev);
                    wr(queue::ANOMALY_OLD, old);
                }
                wr(queue::ANOMALIES, anomalies.wrapping_add(1));
            }
            wr(queue::LAST_OLD, old.wrapping_add(n - 1));
            wr(queue::SIGNALLED, rd(queue::SIGNALLED).wrapping_add(n));
            self.signalling = [0; 2];
        }
        let [word, addr, n] = self.owed;
        if n == 0 {
            return;
        }
        let cmd = Command::AtomicIncrement {
            to: Endpoint {
                x: (word & 0xFF) as u8,
                y: ((word >> 8) & 0xFF) as u8,
                addr,
            },
            value: n,
            ret_local: queue::ATOMIC_RETURN as u32,
        };
        issue(me, &cmd, mover::error::SIGNAL);
        self.signalling = [addr, n];
        self.owed[2] = 0;
    }

    /// The receiver's step: take the next record once its data has landed, begin its writes, and
    /// finish every transfer, in order, whose writes are acknowledged.
    fn receive(&mut self, me: Nic, tracing: bool) {
        while self.seen.wrapping_sub(self.done) < self.depth {
            let n = self.seen.wrapping_add(1);
            let at = self.record_at(ring::RX_RECORDS, n);
            let (first, last) = (rd(at), rd(at + 28));
            // Its place is empty, half written, or still the transfer's a lap before.
            if (first == 0 && n != 0) || first != last || first == n.wrapping_sub(self.depth) {
                break;
            }
            if first != n {
                anomaly(me, mover::error::RECORD_SEQ, n, first);
            }
            self.seen = n;
            stamp(tracing, event::RECORD_SEEN, n);
        }
        // TT-link delivers in order: once no write of the RX queue is outstanding, the data before
        // every record seen is in L1.
        if self.taken != self.seen
            && (rd(mover::LANDING_WAIT) == 0
                || rd(eth::rxq_base(eth::DATA_QUEUE) + eth::rxq::OUTSTANDING_WR_CNT) == 0)
        {
            stamps(tracing, event::LANDED, self.taken, self.seen);
            self.taken = self.seen;
        }
        while self.issued != self.taken {
            let n = self.issued.wrapping_add(1);
            if self.moving.is_none() {
                self.begin_write(n);
            }
            if !self.ask(me, n, false) {
                break;
            }
            self.issued = n;
        }
        while self.done != self.issued {
            let n = self.done.wrapping_add(1);
            if noc::outstanding(me.niu, window_txn(self, n)) != 0 {
                break;
            }
            let [word, addr] = self.held[self.at(n)].signal;
            if word & mover::SIGNAL_VALID != 0 {
                if word & mover::SIGNAL_SELF != 0 {
                    fail(mover::error::SIGNAL);
                }
                if self.owed[2] != 0 && self.owed[..2] != [word, addr] {
                    break;
                }
                self.owed = [word, addr, self.owed[2] + 1];
            }
            stamp(tracing, event::NOC_OUT_DONE, n);
            self.done = n;
            wr(mover::RECEIVED, n);
        }
        self.signal(me);
    }

    /// Check transfer `n`'s record and make it the one whose writes are asked for.
    fn begin_write(&mut self, n: u32) {
        let at = self.record_at(ring::RX_RECORDS, n);
        let (total, pieces, data) = (rd(at + 4), rd(at + 12), rd(at + 16));
        if rd(at + 8) != queue::VECTORED
            || total > queue::window_slot_bytes(self.depth)
            || u64::from(data) + u64::from(pieces) * queue::PIECE_BYTES != u64::from(total)
        {
            fail(mover::error::LENGTH);
        }
        self.held[self.at(n)] = Held {
            total,
            data,
            pieces,
            signal: [rd(at + 20), rd(at + 24)],
        };
        self.moving = Some(Moving {
            table: queue::window_slot(self.depth, n) + u64::from(data),
            pieces,
            ..Moving::default()
        });
    }

    /// Tell the sender, the queue being free, how many transfers are written out and how many have
    /// landed, if it was not told. Both only rise, so a re-sent acknowledgement that reads later
    /// counts is true as well.
    fn acknowledge(&mut self, tracing: bool) -> bool {
        let counts = [self.done, self.taken];
        if self.told == counts {
            return false;
        }
        wr(ring::ACK_STAGE, counts[0]);
        wr(ring::ACK_STAGE + 4, counts[1]);
        publish();
        txq_send(ring::ACK_STAGE, ring::TX_ACKED, 16);
        stamps(tracing, event::ACK_SENT, self.told[0], counts[0]);
        self.told = counts;
        true
    }

    /// One pass: what can begin begins, and nothing is waited for.
    pub(super) fn step(&mut self, me: Nic) {
        let tracing = rd(mover::TRACE) != 0;
        self.receive(me, tracing);
        self.fill(me, tracing);
        for _ in 0..COMMANDS_A_PASS {
            if !txq_free() || !(self.acknowledge(tracing) || self.send(me, tracing)) {
                break;
            }
        }
    }
}

/// `event` stamped for every transfer past `from` up to `to`: one acknowledgement may count several.
fn stamps(tracing: bool, event: u32, from: u32, to: u32) {
    if tracing {
        let mut n = from;
        while n != to {
            n = n.wrapping_add(1);
            stamp(true, event, n);
        }
    }
}
