//! What a stamped entry carries, and which ops of a list are stamped ([`TRACE`], [`TRACE_WINDOW`]).

use super::*;

/// The detail an entry's `ENTRY_BEGIN` and `ENTRY_END` stamps carry
/// (`crate::mailbox::trace::ENTRY_BEGIN`): its op in bits 0..8, and in bits 8..12 what the host
/// needs to tell entries of one op apart ([`entry_arg`]): a `CB`'s stream and action
/// (`stream << 2 | action`), a `WAIT_CREDIT`'s or `CREDIT`'s credit word ([`credit_index`]). 0
/// for every other op.
pub const fn entry_detail(w: &[u32; 8]) -> u32 {
    // The address first, so a mover looks one up in one place.
    let credit = match w[0] {
        op::WAIT_CREDIT => w[1],
        op::CREDIT => w[3],
        _ => 0,
    };
    let arg = match w[0] {
        op::CB => (w[1] & 3) << 2 | (w[2] & 3),
        op::WAIT_CREDIT | op::CREDIT => credit_index(credit),
        _ => 0,
    };
    (w[0] & ENTRY_OP) | arg << 8
}

/// The op bits of an [`entry_detail`].
pub const ENTRY_OP: u32 = 0xff;

/// The op of an [`entry_detail`].
pub const fn entry_op(detail: u32) -> u32 {
    detail & ENTRY_OP
}

/// The argument of an [`entry_detail`].
pub const fn entry_arg(detail: u32) -> u32 {
    (detail >> 8) & 0xf
}

/// Which of [`CREDITS`]'s words `addr` is, or 15 for a word elsewhere (in `crate::l1::LISTED`).
pub const fn credit_index(addr: u32) -> u32 {
    if addr as u64 >= CREDITS && (addr as u64) < CREDITS_END {
        ((addr as u64 - CREDITS) / 16) as u32
    } else {
        15
    }
}
const _: () = assert!(CREDIT_WORDS < 15);

/// What B stamps, in `trace_mode::OPS`, as an entry headed by `CALL` with argument 3 around the
/// wait a split barrier ([`SPLIT_BARRIERS`]) deferred into the next op: from the first entry that
/// cannot run under the barrier (or a pair's end, or a trace chunk's fetch on the coordinator) to
/// the release. The same family as [`trace_mode::FETCH`]: no entry is headed by `CALL`. Its time
/// is the barrier's, which arrived in the op before.
pub const SPLIT_WAIT: u32 = op::CALL | 3 << 8;

/// [`TRACE_WINDOW`]'s flag (a `profile` image's): the window's first op, `lo`, stamps its barrier
/// alone (and B's deferred wait for it, [`SPLIT_WAIT`]). The op before the first one timed only
/// bounds it, so an op too big to share a window with the next is no longer stamped whole as its
/// lead. With the flags, `lo` and `hi` are [`TRACE_WINDOW_OPS`] wide.
pub const TRACE_WINDOW_LEAD_BARE: u32 = 1 << 15;

/// [`TRACE_WINDOW`]'s flag (a `profile` image's): every op of the window stamps its barriers
/// alone. An op whose entries alone would outrun the stamp buffer is timed whole that way, from
/// the barrier before it to its own.
pub const TRACE_WINDOW_BARE: u32 = 1 << 31;

/// The ops [`TRACE_WINDOW`]'s `lo` and `hi` can name beside its flags.
pub const TRACE_WINDOW_OPS: u32 = 1 << 15;

/// A window word's `(lo, hi, flags)` ([`TRACE_WINDOW`], [`TRACE_WINDOW_LEAD_BARE`],
/// [`TRACE_WINDOW_BARE`]).
#[inline]
pub const fn trace_window(word: u32) -> (u32, u32, u32) {
    let mask = TRACE_WINDOW_OPS - 1;
    (
        word & mask,
        (word >> 16) & mask,
        word & (TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE),
    )
}
