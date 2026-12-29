//! E1's NoC requests on this card, and the waits for them.

use super::{fail, rd, wr, Nic, TXN, WAIT_POLLS};
use tt_firmware::noc;
use tt_isa::eth::mover;
use tt_isa::eth::mover::queue;
use tt_isa::noc::niu::{Command, Endpoint, TxnId, MAX_REQUEST_BYTES};

/// Issue `cmd` through `n`, after waiting (bounded,
/// [`mover::error::NOC_CMD`]) for the initiator to be free.
pub(super) fn issue(n: Nic, cmd: &Command, refused: u32) {
    let ctrl = n.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
    let mut polls = 0u32;
    while rd(ctrl) & 1 != 0 {
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::NOC_CMD);
        }
    }
    if noc::issue(n.niu, cmd, n.me, TXN).is_err() {
        fail(refused);
    }
}

/// NoC-copy `len` bytes between a Tensix tile and local L1, in 16 KiB requests.
pub(super) fn noc_copy(me: Nic, tile: (u8, u8, u32), local: u64, len: u32, into_local: bool) {
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_REQUEST_BYTES);
        let remote = Endpoint {
            x: tile.0,
            y: tile.1,
            addr: tile.2 + done,
        };
        let l = (local + done as u64) as u32;
        let cmd = if into_local {
            Command::Read {
                from: remote,
                to_local: l,
                len: n,
            }
        } else {
            Command::Write {
                from_local: l,
                to: remote,
                len: n,
            }
        };
        issue(me, &cmd, mover::error::ALIGNMENT);
        done += n;
    }
    drain(me);
}

/// Wait for every request under [`TXN`] on `n`'s NIU to complete, bounded
/// ([`mover::error::NOC`], the count left in [`queue::NOC_STUCK`]).
pub(super) fn drain(n: Nic) {
    drain_or(n, mover::error::NOC);
}

pub(super) fn drain_or(n: Nic, code: u32) {
    let mut polls = 0u32;
    loop {
        let left = noc::outstanding(n.niu, TXN);
        if left == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            wr(queue::NOC_STUCK, u32::from(left));
            fail(code);
        }
    }
}

/// The NIU's outstanding count is 8 bits wide, so a long vectored transfer
/// waits after every `BATCH_REQUESTS` requests.
pub(super) const BATCH_REQUESTS: u32 = 64;

/// Issue one NoC copy of `len` bytes between `tile` and local L1, in 16 KiB
/// requests, without waiting for it, but never with more than
/// [`BATCH_REQUESTS`] outstanding (`in_flight`: requests since the last wait).
pub(super) fn noc_issue(
    me: Nic,
    tile: (u8, u8, u32),
    local: u64,
    len: u32,
    into_local: bool,
    in_flight: &mut u32,
) {
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_REQUEST_BYTES);
        let remote = Endpoint {
            x: tile.0,
            y: tile.1,
            addr: tile.2 + done,
        };
        let l = (local + done as u64) as u32;
        let cmd = if into_local {
            Command::Read {
                from: remote,
                to_local: l,
                len: n,
            }
        } else {
            Command::Write {
                from_local: l,
                to: remote,
                len: n,
            }
        };
        issue(me, &cmd, mover::error::ALIGNMENT);
        *in_flight += 1;
        if *in_flight >= BATCH_REQUESTS {
            drain(me);
            *in_flight = 0;
        }
        done += n;
    }
}

pub(super) fn txn(id: u32) -> TxnId {
    match TxnId::new(id as u8) {
        Some(t) => t,
        None => fail(mover::error::RING),
    }
}

/// Issue `cmd` under `id`, after waiting (bounded) for the initiator.
pub(super) fn issue_as(n: Nic, cmd: &Command, id: TxnId) {
    let ctrl = n.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
    let mut polls = 0u32;
    while rd(ctrl) & 1 != 0 {
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::NOC_CMD);
        }
    }
    if noc::issue(n.niu, cmd, n.me, id).is_err() {
        fail(mover::error::ALIGNMENT);
    }
}

/// Wait (bounded) for every request under `id`.
pub(super) fn drain_id(n: Nic, id: TxnId) {
    let mut polls = 0u32;
    loop {
        let left = noc::outstanding(n.niu, id);
        if left == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            wr(queue::NOC_STUCK, u32::from(left));
            fail(mover::error::NOC);
        }
    }
}
