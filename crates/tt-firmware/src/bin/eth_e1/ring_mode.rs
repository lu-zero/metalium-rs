//! Ring mode (`tt_isa::eth::mover::ring`, `docs/guide/multi-card.md`).

use super::link::{txq_free, txq_idle, txq_send};
use super::requests::{drain, drain_id, issue, issue_as, txn};
use super::transfer::{doorbell, signal};
use super::{fail, rd, reached, stamp, wr, Nic};
use tt_firmware::{cycles, mailbox_word, noc, publish};
use tt_isa::eth::mover::{event, queue, ring};
use tt_isa::eth::{self, mover};
use tt_isa::mailbox::offset;
use tt_isa::noc::niu::{Command, Endpoint, MAX_REQUEST_BYTES};

/// The ring's geometry, checked: set by the host before E1 starts, read once.
#[derive(Copy, Clone)]
struct Geometry {
    depth: u32,
    slot: u32,
}

fn geometry() -> Geometry {
    let (depth, slot) = (rd(ring::DEPTH), rd(ring::SLOT_BYTES));
    if depth == 0
        || depth > ring::MAX_DEPTH
        || slot == 0
        || slot % 16 != 0
        || slot > ring::SLOT_MAX
        || u64::from(depth) * u64::from(slot) > ring::SLOTS_BYTES
    {
        fail(mover::error::RING);
    }
    Geometry { depth, slot }
}

/// Whether `[at, at + n * size)` lies in the descriptors' region.
fn in_descriptors(at: u32, n: u32, size: u64) -> bool {
    let (at, end) = (u64::from(at), u64::from(at) + u64::from(n) * size);
    at % 16 == 0 && at >= ring::DESCRIPTORS.start && end <= ring::DESCRIPTORS.end
}

/// One side's tables, read while the side is idle (the host loads them only
/// then: `Mover::load_ring`), so a page costs no read of them. `len` zero:
/// the side is off.
#[derive(Copy, Clone, Default)]
struct Tables {
    len: u32,
    base: u32,
    entries: u32,
    pieces: u64,
    pieces_n: u32,
}

/// A side's tables from its words, `LEN` first: the host writes it last.
fn tables(len_at: u64, base_at: u64, entry_at: u64, piece_at: u64, piece_n: u64) -> Tables {
    let len = rd(len_at);
    if len == 0 {
        return Tables::default();
    }
    let (entries, pieces, pieces_n) = (rd(entry_at), rd(piece_at), rd(piece_n));
    if len > ring::MAX_ENTRIES
        || !in_descriptors(entries, len, ring::ENTRY_BYTES)
        || !in_descriptors(pieces, pieces_n, ring::PIECE_BYTES)
    {
        fail(mover::error::RING);
    }
    Tables {
        len,
        base: rd(base_at),
        entries,
        pieces: u64::from(pieces),
        pieces_n,
    }
}

/// Page `page`'s entry: its index and `[first piece, pieces, len, signal
/// word, signal address]`, its pieces checked inside the table.
fn entry_of(t: &Tables, page: u32) -> (u32, [u32; 5]) {
    let i = page.wrapping_sub(t.base) % t.len;
    let at = u64::from(t.entries) + u64::from(i) * ring::ENTRY_BYTES;
    let w = [rd(at), rd(at + 4), rd(at + 8), rd(at + 12), rd(at + 16)];
    if w[1] > ring::MAX_PAGE_PIECES || w[0].checked_add(w[1]).is_none_or(|e| e > t.pieces_n) {
        fail(mover::error::RING);
    }
    (i, w)
}

/// A page's or a piece's bytes in its slot: nonzero whole 16-byte units.
fn check_in_slot(off: u32, len: u32, slot: u32) {
    if len == 0 || len % 16 != 0 || off % 16 != 0 || off.checked_add(len).is_none_or(|e| e > slot) {
        fail(mover::error::RING);
    }
}

/// The sender's state: its tables and producer, the next page to fill, to
/// send, the partner's pages written out (its acknowledgement), a record
/// owed, the bytes of page `sent` already on the queue, and each slot's
/// page as its fill read it (`[entry, len]`).
struct Tx {
    tables: Tables,
    local_bell: bool,
    /// The producer's `freed` word, `[xy, addr]`.
    freed: [u32; 2],
    fill: u32,
    sent: u32,
    acked: u32,
    record: bool,
    off: u32,
    page: [[u32; 2]; ring::MAX_DEPTH as usize],
    /// The pages and bytes of the batch on the queue (from `sent`).
    batch: u32,
    bytes: u32,
    /// The stamp-free span's marks (`ring::SPAN_FROM`, `SPAN_TO`), and
    /// whether its end is written.
    span: [u32; 2],
    span_ended: bool,
    /// `ring::PROBE_DATA_ONLY`: 1 data only, 2 reads only.
    probe: u32,
}

/// The receiver's state: its tables, records seen, pages landed (their data
/// in L1), write-outs issued, pages done, the last count acknowledged, and
/// each slot's page as its record's check read it (`[first piece, pieces,
/// signal word, signal address]`).
struct Rx {
    tables: Tables,
    landing_wait: bool,
    seen: u32,
    landed: u32,
    issued: u32,
    done: u32,
    ack_sent: u32,
    page: [[u32; 4]; ring::MAX_DEPTH as usize],
}

fn slot_of(base: u64, g: Geometry, page: u32) -> u64 {
    base + u64::from(page % g.depth) * u64::from(g.slot)
}

fn record_of(base: u64, g: Geometry, page: u32) -> u64 {
    base + u64::from(page % g.depth) * ring::RECORD_BYTES
}

/// The sender's tables and producer, re-read while it is idle.
fn tx_refresh(t: &mut Tx) {
    if t.fill != t.acked || t.record || t.off != 0 {
        return;
    }
    t.tables = tables(
        ring::TX_LEN,
        ring::TX_BASE,
        ring::TX_ENTRY_AT,
        ring::TX_PIECE_AT,
        ring::TX_PIECE_N,
    );
    // The rest only once the host has loaded a list: it writes `TX_LEN` last,
    // so with `TX_LEN` zero these words may be half-written (silicon run
    // `1795978440`: a producer pair half-written, read between, `RING`).
    if t.tables.len == 0 {
        return;
    }
    t.local_bell = rd(queue::DOORBELL_X) == mover::NO_TILE;
    t.freed = [rd(ring::TX_FREED_XY), rd(ring::TX_FREED_ADDR)];
    t.probe = rd(ring::PROBE_DATA_ONLY);
    let span = [rd(ring::SPAN_FROM), rd(ring::SPAN_TO)];
    if span != t.span {
        t.span = span;
        t.span_ended = false;
    }
}

/// The sender's fills: take the partner's acknowledgement (freeing slots and,
/// if asked, crediting the producer), then begin every fill whose slot is
/// free and whose doorbell has rung (pulled pages' reads under their own IDs,
/// at most `READ_TXNS` pages ahead of the queue).
fn tx_fill(me: Nic, g: Geometry, t: &mut Tx, tracing: bool) {
    let acked = if t.probe != 0 {
        t.acked
    } else {
        rd(ring::TX_ACKED)
    };
    if acked != t.acked {
        if !t.span_ended && t.span[1] != 0 && reached(acked, t.span[1]) {
            wr(ring::SPAN_END, cycles());
            t.span_ended = true;
        }
        stamp(tracing, event::ACK_SEEN, acked);
        let [xy, addr] = t.freed;
        if xy & 0xFF != mover::NO_TILE {
            let cmd = Command::AtomicIncrement {
                to: Endpoint {
                    x: (xy & 0xFF) as u8,
                    y: ((xy >> 8) & 0xFF) as u8,
                    addr,
                },
                value: acked.wrapping_sub(t.acked),
                ret_local: queue::ATOMIC_RETURN as u32,
            };
            issue(me, &cmd, mover::error::SIGNAL);
            drain(me);
        }
        t.acked = acked;
    }
    tx_refresh(t);
    if t.tables.len == 0 {
        return;
    }
    let mut ready: Option<u32> = None;
    let start = t.fill;
    loop {
        let f = t.fill;
        // Its slot free (TX and the partner's RX alike), and no more pages
        // read ahead than IDs to tell them apart.
        if f.wrapping_sub(t.acked) >= g.depth || f.wrapping_sub(t.sent) >= ring::READ_TXNS {
            break;
        }
        let bell = match ready {
            Some(r) => r,
            None => {
                let r = if t.local_bell {
                    rd(ring::READY)
                } else {
                    doorbell(me)
                };
                ready = Some(r);
                r
            }
        };
        if !reached(bell, f.wrapping_add(1)) {
            break;
        }
        let (i, e) = entry_of(&t.tables, f);
        check_in_slot(0, e[2], g.slot);
        if f.wrapping_add(1) == t.span[0] {
            wr(ring::SPAN_START, cycles());
        }
        stamp(tracing, event::SEND_PICKUP, f.wrapping_add(1));
        t.page[(f % g.depth) as usize] = [i, e[2]];
        let slot = slot_of(ring::TX_SLOTS, g, f);
        let id = txn(u32::from(ring::READ_TXN_BASE) + f % ring::READ_TXNS);
        for p in 0..e[1] {
            let at = t.tables.pieces + u64::from(e[0] + p) * ring::PIECE_BYTES;
            let (xy, addr, off, plen) = (rd(at), rd(at + 4), rd(at + 8), rd(at + 12));
            check_in_slot(off, plen, e[2]);
            if addr % 16 != 0 {
                fail(mover::error::ALIGNMENT);
            }
            let mut done = 0;
            while done < plen {
                let n = (plen - done).min(MAX_REQUEST_BYTES);
                let cmd = Command::Read {
                    from: Endpoint {
                        x: (xy & 0xFF) as u8,
                        y: ((xy >> 8) & 0xFF) as u8,
                        addr: addr + done,
                    },
                    to_local: (slot + u64::from(off + done)) as u32,
                    len: n,
                };
                issue_as(me, &cmd, id);
                done += n;
            }
        }
        t.fill = f.wrapping_add(1);
    }
    if t.fill != start {
        wr(ring::TX_FILLED, t.fill);
    }
}

/// The sender's next command on the queue, if it has one: a record owed,
/// else the next chunk of the next filled page (its reads landed), whose
/// last chunk stages its record.
fn tx_send(me: Nic, g: Geometry, t: &mut Tx, tracing: bool) -> bool {
    let s = t.sent;
    if t.record {
        txq_send(
            record_of(ring::TX_RECORDS, g, s),
            record_of(ring::RX_RECORDS, g, s),
            ring::RECORD_BYTES as u32,
        );
        t.record = false;
        t.sent = s.wrapping_add(t.batch);
        wr(ring::TX_SENT, t.sent);
        stamp(tracing, event::RECORD_SENT, t.sent);
        return true;
    }
    if s == t.fill {
        return false;
    }
    if t.off == 0 {
        // A batch: the filled pages from `s` whose reads have landed (a
        // pushed page's slot is the producer's to fill, its own wait on its
        // `freed` word), in contiguous slots (no wrap), every one but the
        // last whole: one data range and one record for all of them.
        // At most half the ring (its acknowledgement then overlaps the other
        // half's sending) and one TT-link command (a page past one goes
        // alone): a batch of the whole ring stalled each lap for the ack's
        // round trip (stage 1 at `69e1955`: 32 KiB x 4 fell 37.5 -> 28 GB/s).
        let room = (g.depth - s % g.depth).min((g.depth / 2).max(1));
        let (mut n, mut bytes) = (0u32, 0u32);
        while n < room && s.wrapping_add(n) != t.fill {
            let k = s.wrapping_add(n);
            let id = txn(u32::from(ring::READ_TXN_BASE) + k % ring::READ_TXNS);
            if noc::outstanding(me.niu, id) != 0 {
                break;
            }
            let len = t.page[(k % g.depth) as usize][1];
            if n > 0 && n * g.slot + len > mover::TT_LINK_CHUNK {
                break;
            }
            n += 1;
            bytes = (n - 1) * g.slot + len;
            if len != g.slot {
                break;
            }
        }
        if n == 0 {
            return false;
        }
        t.batch = n;
        t.bytes = bytes;
        stamp(tracing, event::NOC_IN_DONE, s.wrapping_add(n));
        if t.probe == 2 {
            // The read probe: the pages' reads have landed; nothing is sent.
            t.sent = s.wrapping_add(n);
            t.acked = t.sent;
            wr(ring::TX_SENT, t.sent);
            if !t.span_ended && t.span[1] != 0 && reached(t.sent, t.span[1]) {
                wr(ring::SPAN_END, cycles());
                t.span_ended = true;
            }
            return true;
        }
    }
    let rx = slot_of(ring::RX_SLOTS, g, s);
    let chunk = (t.bytes - t.off).min(mover::TT_LINK_CHUNK);
    txq_send(
        slot_of(ring::TX_SLOTS, g, s) + u64::from(t.off),
        rx + u64::from(t.off),
        chunk,
    );
    t.off += chunk;
    if t.off < t.bytes {
        return true;
    }
    t.off = 0;
    let n = t.batch;
    let last = s.wrapping_add(n - 1);
    let [i, _] = t.page[(s % g.depth) as usize];
    let len = t.page[(last % g.depth) as usize][1];
    stamp(tracing, event::DATA_SENT, s.wrapping_add(n));
    if t.probe != 0 {
        // The probe: no record, the slots free at once.
        t.sent = s.wrapping_add(n);
        t.acked = t.sent;
        wr(ring::TX_SENT, t.sent);
        if !t.span_ended && t.span[1] != 0 && reached(t.sent, t.span[1]) {
            wr(ring::SPAN_END, cycles());
            t.span_ended = true;
        }
        return true;
    }
    // The slot's record stage: its last record (a batch from page s - depth
    // or earlier) arrived, as the slot's acknowledgement says.
    let at = record_of(ring::TX_RECORDS, g, s);
    let seq = s.wrapping_add(1);
    for (k, v) in [seq, len, i, rx as u32, n, 0, 0, seq].iter().enumerate() {
        wr(at + k as u64 * 4, *v);
    }
    // In L1 before the queue reads it.
    publish();
    t.record = true;
    true
}

/// The receiver's tables, re-read while it is idle.
fn rx_refresh(r: &mut Rx) {
    if r.seen != r.done || r.ack_sent != r.done {
        return;
    }
    r.tables = tables(
        ring::RX_LEN,
        ring::RX_BASE,
        ring::RX_ENTRY_AT,
        ring::RX_PIECE_AT,
        ring::RX_PIECE_N,
    );
    r.landing_wait = rd(mover::LANDING_WAIT) != 0;
}

/// The receiver's step: records seen in order (each checked against the
/// slot and entry it should name, its entry read once), the landing
/// watermark, write-outs issued under each slot's ID, and pages completed in
/// order (signals after).
fn rx_step(me: Nic, g: Geometry, r: &mut Rx, tracing: bool) {
    rx_refresh(r);
    if r.tables.len == 0 {
        return;
    }
    loop {
        let at = record_of(ring::RX_RECORDS, g, r.seen);
        let (w0, w7) = (rd(at), rd(at + 28));
        let seq = r.seen.wrapping_add(1);
        if w0 != w7 || w0 != seq {
            // A whole record from a later page than this one is out of
            // order; an earlier one (the slot's last batch, or none) waits.
            if w0 == w7 && w0 != 0 && (w0.wrapping_sub(seq) as i32) > 0 {
                fail(mover::error::RING_ORDER);
            }
            break;
        }
        let (i, _) = entry_of(&r.tables, r.seen);
        if rd(at + 8) != i || u64::from(rd(at + 12)) != slot_of(ring::RX_SLOTS, g, r.seen) {
            fail(mover::error::RING_ORDER);
        }
        let n = rd(at + 16);
        if n == 0 || n > g.depth - r.seen % g.depth {
            fail(mover::error::RING);
        }
        check_in_slot(0, rd(at + 4), g.slot);
        for k in 0..n {
            let page = r.seen.wrapping_add(k);
            let (_, e) = entry_of(&r.tables, page);
            r.page[(page % g.depth) as usize] = [e[0], e[1], e[3], e[4]];
        }
        r.seen = r.seen.wrapping_add(n);
        stamp(tracing, event::RECORD_SEEN, r.seen);
        wr(ring::RX_SEEN, r.seen);
    }
    // Everything accepted before the records just seen is in L1 once the RX
    // queue has no write outstanding (`mover::LANDING_WAIT`).
    if r.landed != r.seen {
        let committed = !r.landing_wait
            || rd(eth::rxq_base(eth::DATA_QUEUE) + eth::rxq::OUTSTANDING_WR_CNT) == 0;
        if committed {
            r.landed = r.seen;
            stamp(tracing, event::LANDED, r.landed);
        } else {
            wr(
                ring::RX_LAND_STALLS,
                rd(ring::RX_LAND_STALLS).wrapping_add(1),
            );
        }
    }
    while r.issued != r.landed && r.issued.wrapping_sub(r.done) < ring::MAX_DEPTH {
        let [first, pieces, _, _] = r.page[(r.issued % g.depth) as usize];
        let slot = slot_of(ring::RX_SLOTS, g, r.issued);
        let id = txn(u32::from(ring::WRITE_TXN_BASE) + r.issued % ring::WRITE_TXNS);
        for p in 0..pieces {
            let at = r.tables.pieces + u64::from(first + p) * ring::PIECE_BYTES;
            let (off, plen, xy, addr) = (rd(at), rd(at + 4), rd(at + 8), rd(at + 12));
            check_in_slot(off, plen, g.slot);
            if addr % 16 != 0 {
                fail(mover::error::ALIGNMENT);
            }
            let mut done = 0;
            while done < plen {
                let n = (plen - done).min(MAX_REQUEST_BYTES);
                let cmd = Command::Write {
                    from_local: (slot + u64::from(off + done)) as u32,
                    to: Endpoint {
                        x: (xy & 0xFF) as u8,
                        y: ((xy >> 8) & 0xFF) as u8,
                        addr: addr + done,
                    },
                    len: n,
                };
                issue_as(me, &cmd, id);
                done += n;
            }
        }
        r.issued = r.issued.wrapping_add(1);
    }
    let start = r.done;
    while r.done != r.issued {
        let id = txn(u32::from(ring::WRITE_TXN_BASE) + r.done % ring::WRITE_TXNS);
        if noc::outstanding(me.niu, id) != 0 {
            break;
        }
        let [_, _, word, addr] = r.page[(r.done % g.depth) as usize];
        r.done = r.done.wrapping_add(1);
        stamp(tracing, event::NOC_OUT_DONE, r.done);
        // After its writes (and every earlier page's) are acknowledged.
        signal(me, word, addr);
    }
    if r.done != start {
        wr(ring::RX_DONE, r.done);
    }
}

/// The receiver's acknowledgement, if it owes one: its pages done.
fn rx_ack(r: &mut Rx, tracing: bool) -> bool {
    if r.ack_sent == r.done {
        return false;
    }
    wr(ring::ACK_STAGE, r.done);
    publish();
    txq_send(ring::ACK_STAGE, ring::TX_ACKED, 16);
    r.ack_sent = r.done;
    stamp(tracing, event::ACK_SENT, r.done);
    true
}

/// Wait (bounded) for every ring request and the queue: nothing in flight.
fn ring_quiesce(me: Nic) {
    for id in u32::from(ring::WRITE_TXN_BASE)..u32::from(ring::READ_TXN_BASE) + ring::READ_TXNS {
        drain_id(me, txn(id));
    }
    txq_idle();
}

/// Queue commands a loop pass at most: the queue latches one at a time, so
/// a pass that finds it free gives it what is owed (a record, an
/// acknowledgement, the next chunk) until it is busy (the meter, run
/// `1795972756`: one command a pass held a page to ~3 passes, ~1 us).
pub(super) const COMMANDS_A_PASS: u32 = 4;

pub(super) fn ring_main(me: Nic) -> ! {
    let g = geometry();
    let sent = rd(ring::TX_SENT);
    let mut t = Tx {
        tables: Tables::default(),
        local_bell: true,
        freed: [mover::NO_TILE, 0],
        // A fill begun but not sent by an earlier start is begun again.
        fill: sent,
        sent,
        acked: rd(ring::TX_ACKED),
        record: false,
        off: 0,
        page: [[0; 2]; ring::MAX_DEPTH as usize],
        batch: 0,
        bytes: 0,
        span: [0, 0],
        span_ended: true,
        probe: 0,
    };
    let done = rd(ring::RX_DONE);
    let mut r = Rx {
        tables: Tables::default(),
        landing_wait: true,
        seen: done,
        landed: done,
        issued: done,
        done,
        ack_sent: done,
        page: [[0; 4]; ring::MAX_DEPTH as usize],
    };
    let mut beat: u32 = 0;
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        wr(queue::PHASE, 0);
        // Every poll below goes through a fence (MemoryOrdering.md:59).
        publish();
        if rd(queue::QUIESCE) != 0 {
            ring_quiesce(me);
            wr(queue::QUIESCED, 1);
            publish();
            loop {
                beat = beat.wrapping_add(1);
                wr(mailbox_word(offset::HEARTBEAT), beat);
                publish();
            }
        }
        let tracing = rd(mover::TRACE) != 0;
        tx_fill(me, g, &mut t, tracing);
        rx_step(me, g, &mut r, tracing);
        // The sender's record first (it frees the receiver), then an
        // acknowledgement owed, then the next data.
        let mut busy = false;
        for _ in 0..COMMANDS_A_PASS {
            if !txq_free() {
                busy = true;
                break;
            }
            let gave = (t.record && tx_send(me, g, &mut t, tracing))
                || rx_ack(&mut r, tracing)
                || tx_send(me, g, &mut t, tracing);
            if !gave {
                break;
            }
        }
        if busy && (t.record || t.sent != t.fill || r.ack_sent != r.done) {
            wr(ring::TX_QUEUE_BUSY, rd(ring::TX_QUEUE_BUSY).wrapping_add(1));
        }
    }
}
