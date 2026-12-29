//! The Ethernet-tile image, on RISCV E1: a data mover between chips.
//!
//! Protocol and layout are `tt_isa::eth::mover`, which the host shares. This
//! image is both ends of a link: it sends what the host asks it to, and forwards
//! what its partner sends it. It also keeps the heartbeat, so the host can tell a
//! stuck mover from a dead core.

#![no_std]
#![no_main]

use tt_firmware::{cycles, l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::eth::{mover, mover::event, mover::queue, mover::ring};
use tt_isa::mailbox::offset;
use tt_isa::noc::niu::{Niu, TxnId};

#[path = "eth_e1/link.rs"]
mod link;
#[path = "eth_e1/requests.rs"]
mod requests;
#[path = "eth_e1/ring_mode.rs"]
mod ring_mode;
#[path = "eth_e1/transfer.rs"]
mod transfer;
#[path = "eth_e1/window_mode.rs"]
mod window_mode;

use requests::drain_or;
use ring_mode::ring_main;
use transfer::{anomaly, descriptor, doorbell, entry, legacy, receive, send};
use window_mode::Window;

const TXN: TxnId = match TxnId::new(1) {
    Some(t) => t,
    None => panic!(),
};

fn rd(addr: u64) -> u32 {
    // SAFETY: every address used is a fixed, aligned word in customer L1 or an
    // Ethernet MMIO register.
    unsafe { l1_read32(addr) }
}

fn wr(addr: u64, v: u32) {
    // SAFETY: as `rd`.
    unsafe { l1_write32(addr, v) }
}

/// Polls before any wait of this image gives up: far past any request's or
/// command's time (a 128 KiB transfer drains in microseconds) and well inside
/// the host's 2-second deadline, so a wait that would never end is reported
/// with its own error code instead of stopping the loop with no word said.
const WAIT_POLLS: u32 = 20_000_000;

/// Which NIU E1 issues on, and this tile's coordinate as it names it.
#[derive(Copy, Clone)]
struct Nic {
    niu: Niu,
    me: (u8, u8),
}

/// Note the step the loop is in ([`queue::PHASE`]), for a host reading a
/// stalled end.
fn phase(event: u32) {
    wr(queue::PHASE, event);
    publish();
}

/// Record `event` for `seq` in the trace ring, if the host asked
/// (`mover::TRACE`) and there is room. Stamped by this core's own counter.
fn trace(event: u32, seq: u32) {
    phase(event);
    if rd(mover::TRACE) == 0 {
        return;
    }
    let n = rd(mover::TRACE_COUNT);
    if n >= mover::TRACE_EVENTS {
        return;
    }
    let t = cycles();
    let at = mover::TRACE_RING + n as u64 * mover::TRACE_RECORD_BYTES;
    wr(at, event);
    wr(at + 4, seq);
    wr(at + 8, t);
    wr(at + 12, 0);
    wr(mover::TRACE_COUNT, n + 1);
}

fn fail(code: u32) -> ! {
    wr(mover::ERROR, code);
    publish();
    tt_firmware::fail(code)
}

/// `a` has reached `b`, modulo 2^32.
fn reached(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// Note a step: the breadcrumb (no fence: the loop's top publishes), and the
/// trace ring if the pass found tracing on.
fn stamp(tracing: bool, event: u32, seq: u32) {
    wr(queue::PHASE, event);
    if tracing {
        let n = rd(mover::TRACE_COUNT);
        if n < mover::TRACE_EVENTS {
            let at = mover::TRACE_RING + n as u64 * mover::TRACE_RECORD_BYTES;
            wr(at, event);
            wr(at + 4, seq);
            wr(at + 8, cycles());
            wr(at + 12, 0);
            wr(mover::TRACE_COUNT, n + 1);
        }
    }
}

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // NoC #1 when the host asks: base firmware on E0 uses NoC #0 at the same
    // time on Blackhole (`queue::NOC`). Its own coordinate there from the NIU.
    let me = if rd(queue::NOC) != 0 {
        Nic {
            niu: Niu::Noc1,
            me: noc::me(Niu::Noc1),
        }
    } else {
        Nic {
            niu: Niu::Noc0,
            me: (rd(mover::MY_X) as u8, rd(mover::MY_Y) as u8),
        }
    };
    // A count left on this NIU by an earlier image held in reset mid-request
    // would make every wait here wrong: wait for it to drain, or say so.
    drain_or(me, mover::error::NOC_INHERITED);
    if rd(ring::MODE) != 0 {
        ring_main(me);
    }
    let (mut posted, mut received) = (rd(mover::SENT), rd(mover::RECEIVED));
    let mut window = Window::new();
    let mut beat: u32 = 0;
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        wr(queue::PHASE, 0);
        // Nothing written by the NoC or the RX queue invalidates the L0 data
        // cache (MemoryOrdering.md:59), so every poll goes through a fence.
        publish();
        // Every step but a window's drains its requests before the loop comes
        // back here, so then nothing is in flight: acknowledge, and issue
        // nothing more.
        if rd(queue::QUIESCE) != 0 {
            if let Some(w) = &window {
                w.quiesce(me);
            }
            wr(queue::QUIESCED, 1);
            publish();
            loop {
                beat = beat.wrapping_add(1);
                wr(mailbox_word(offset::HEARTBEAT), beat);
                publish();
            }
        }
        let seq = rd(mover::SEND_SEQ);
        if seq != 0 && seq != posted {
            send(me, seq, &descriptor());
            posted = seq;
        }
        // A whole record (words 0 and 7 agree; a half-written one is not
        // looked at): empty, idle (the last, again), the next, or an anomaly.
        let r = rd(mover::INBOX);
        if r != 0 && r != received && rd(mover::INBOX + 28) == r {
            if r != mover::next_seq(received) && !legacy() {
                anomaly(me, mover::error::RECORD_SEQ, mover::next_seq(received), r);
            }
            receive(me, r);
            received = r;
        }
        // An acknowledgement: empty, idle (the last), the send outstanding,
        // or an anomaly.
        let ack = rd(mover::ACK);
        if ack != 0 && ack != rd(mover::ACKED) {
            let sent = rd(mover::SENT);
            if ack != sent && !legacy() {
                anomaly(me, mover::error::ACK_SEQ, sent, ack);
            }
            trace(event::ACK_SEEN, ack);
            wr(mover::ACKED, ack);
        }
        if let Some(w) = &mut window {
            w.step(me);
            continue;
        }
        // Queue mode: the next transfer, once its doorbell has rung and the
        // partner's landing buffer is free (every send acknowledged). Never a
        // blocking wait here, so a receive is never held behind a send.
        let len = rd(queue::LEN);
        if len > queue::MAX {
            fail(mover::error::LENGTH);
        }
        if len != 0 && rd(mover::ACKED) == rd(mover::SENT) {
            let issued = rd(queue::ISSUED);
            let n = issued.wrapping_add(1);
            let limit = rd(queue::LIMIT);
            if (limit == 0 || (limit.wrapping_sub(n) as i32) >= 0)
                && (doorbell(me).wrapping_sub(n) as i32) >= 0
            {
                let seq = rd(mover::SENT).wrapping_add(1).max(1);
                send(me, seq, &entry(issued.wrapping_sub(rd(queue::BASE)) % len));
                wr(queue::ISSUED, n);
                publish();
            }
        }
    }
}
