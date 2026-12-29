//! The link's transmit queue: its commands, and the waits for it.

use super::{fail, rd, wr, WAIT_POLLS};
use tt_isa::eth::{self, mover};

/// Wait for TXQ `DATA_QUEUE` to be ready for a command, bounded
/// ([`mover::error::LINK`]). BH-55: `CMD` is read before every `STATUS` read,
/// never `STATUS` back to back (tt-metal `tunneling.h:73-82`).
pub(super) fn txq_idle() {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let mut polls = 0u32;
    loop {
        let _ = rd(q + eth::txq::CMD);
        if rd(q + eth::txq::STATUS) & eth::txq::STATUS_CMD_ONGOING == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::LINK);
        }
    }
}

/// TT-link-write `len` bytes of local `src` to the partner's `dst`, in chunks.
pub(super) fn tt_link(src: u64, dst: u64, len: u32) {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let cmd = match eth::TxCommand::L1Write.word(eth::DATA_QUEUE) {
        Some(c) => c,
        None => unreachable!(),
    };
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(mover::TT_LINK_CHUNK);
        txq_idle();
        wr(
            q + eth::txq::TRANSFER_START_ADDR,
            (src + done as u64) as u32,
        );
        wr(q + eth::txq::TRANSFER_SIZE_BYTES, n);
        wr(q + eth::txq::DEST_ADDR, (dst + done as u64) as u32);
        wr(q + eth::txq::CMD, cmd);
        // EthernetTxRx.md: read CMD back before STATUS.
        let _ = rd(q + eth::txq::CMD);
        done += n;
    }
    txq_idle();
}

/// Whether TXQ `DATA_QUEUE` would take a command now (BH-55: `CMD` read
/// before `STATUS`). Never waits: the ring's loop does other work meanwhile.
pub(super) fn txq_free() -> bool {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let _ = rd(q + eth::txq::CMD);
    rd(q + eth::txq::STATUS) & eth::txq::STATUS_CMD_ONGOING == 0
}

/// One TT-link L1 write of at most `TT_LINK_CHUNK` bytes, the queue free.
pub(super) fn txq_send(src: u64, dst: u64, len: u32) {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let cmd = match eth::TxCommand::L1Write.word(eth::DATA_QUEUE) {
        Some(c) => c,
        None => unreachable!(),
    };
    wr(q + eth::txq::TRANSFER_START_ADDR, src as u32);
    wr(q + eth::txq::TRANSFER_SIZE_BYTES, len);
    wr(q + eth::txq::DEST_ADDR, dst as u32);
    wr(q + eth::txq::CMD, cmd);
    let _ = rd(q + eth::txq::CMD);
}
